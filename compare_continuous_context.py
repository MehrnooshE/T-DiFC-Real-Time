"""
Continuous laser: how much of the previous 60-s buffer the real-time analysis should stitch in.

For each scan (the first --hours of its 2-h recording files), the recording is replayed in 10-s
chunks through tdifc.streaming (continuous laser, 60-s buffers, candidates in the last 1 s of a
buffer left for the next one) with several settings of the stitched signal, and compared with
the offline per-file preprocessing (scan_preprocessing.preprocess_regular, the fusion pipeline):

  stitched  1 s  = the 1-s tail only          (CONT_CONTEXT_S = 0)
            2 s  = 1-s tail + 1 s before it   (CONT_CONTEXT_S = 1; the app: on the 2-s grid)
            4 s  = 1-s tail + 3 s             (CONT_CONTEXT_S = 3)
            5 s  = 1-s tail + 4 s             (CONT_CONTEXT_S = 4)
           10 s  = 1-s tail + 9 s             (CONT_CONTEXT_S = 9)
           20 s  = 1-s tail + 19 s            (CONT_CONTEXT_S = 19)
  each as specified, and with the stretch's start moved back onto the recording's 2-s grid
  (CONT_ALIGN_GRID: the adaptive threshold is set per 2-s block counted from the start).

For every setting: candidates found offline only (missed) / in real time only (extra), the same
for detected cells (probability >= cut-off, 5-seed model), where in the buffer the differences
are, the computing time of each buffer's analysis, and the delay from a peak to its report
(recording time: when the buffer that holds it is analysed).

Candidates within 5 s of the boundary between two offline files are left out of the comparison
(the offline files are analysed separately; the real-time stream runs across them).

Usage:  python compare_continuous_context.py "<scan folder>" ["<scan folder>" ...] [--hours 10]
        [--out results/continuous_context]
Writes: per_scan.csv, summary.csv, differences.csv, buffer_times.csv, run_info.txt and the plots
        candidates_vs_offline.png, where_in_buffer.png, buffer_time.png, report_delay.png
"""
import argparse
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import scipy.io as sio

FS = 2000
CHUNK = 10 * FS
TOL = 2                       # samples within which an offline and a real-time candidate are the same
BOUNDARY_S = 5                # candidates this close to a boundary between offline files are left out
SETTINGS = [                  # (label, CONT_CONTEXT_S, CONT_ALIGN_GRID); stitched = 1-s tail + context
    (f"{ctx + 1} s" + (", 2-s grid" if grid else ""), ctx, grid)
    for grid in (False, True) for ctx in (0, 1, 3, 4, 9, 19)
]
STITCHED = sorted({ctx + 1 for _, ctx, _ in SETTINGS})   # 1, 2, 4, 5, 10, 20 s


def natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def recording_files(folder, hours):
    """The scan's .mat recording files in order, as many as needed for `hours`."""
    files = sorted((f for f in os.listdir(folder) if f.lower().endswith(".mat")
                    and os.path.getsize(os.path.join(folder, f)) > 20e6), key=natural_key)
    out, total = [], 0.0
    for f in files:
        if total >= hours * 3600 - 1:
            break
        path = os.path.join(folder, f)
        shape = {name: shp for name, shp, _ in sio.whosmat(path)}["data"]   # (samples, channels)
        out.append(path)
        total += shape[0] / FS
    return out


def scan_name(folder):
    """'.../BCL12-3/Injected' -> 'BCL12-3 Injected'; otherwise the folder's name."""
    parts = os.path.normpath(folder).split(os.sep)
    return f"{parts[-2]} {parts[-1]}" if parts[-1] in ("Injected", "Control") else parts[-1]


def load(path):
    d = sio.loadmat(path)["data"]
    return np.asarray(d[:, 0], np.float64), np.asarray(d[:, 1], np.float64)


def score(model, X, M):
    """5-seed probabilities, as the app scores (ALS + Ch2 scaling, batches of 200)."""
    from tdifc import spectral as spc
    probs = []
    for a in range(0, len(X), 200):
        als = spc.als_scaled(X[a:a + 200], progress=False)
        probs.append(model.predict(X[a:a + 200], M[a:a + 200], als=als))
    return np.concatenate(probs) if probs else np.empty(0)


def match(pk_off, p):
    """Index of the offline candidate within TOL samples of p, or -1."""
    j = np.searchsorted(pk_off, p)
    near = [i for i in (j - 1, j) if 0 <= i < len(pk_off) and abs(pk_off[i] - p) <= TOL]
    return min(near, key=lambda i: abs(pk_off[i] - p)) if near else -1


def run_scan(folder, hours):
    """Offline and real-time analysis of one scan; returns its comparison rows."""
    import torch
    from tdifc import paths, streaming, scan_preprocessing as sc
    from tdifc.model import FusionEnsemble
    torch.set_num_threads(2)
    scan = scan_name(folder)
    model = FusionEnsemble(paths.MODEL_PATH)
    cut = model.cut_off
    files = recording_files(folder, hours)
    n_max = int(hours * 3600 * FS)

    # offline: each 2-h file on its own, as the pipeline does
    t0 = time.time()
    pk_off, X_off, M_off, bounds, start = [], [], [], [], 0
    for f in files:
        ch1, ch2 = load(f)
        ch1, ch2 = ch1[:n_max - start], ch2[:n_max - start]
        s1, s2, pk, _ = sc.preprocess_regular(pd.DataFrame({"Ch1": ch1, "Ch2": ch2}))
        _, X, M = sc.build_windows(s1, s2, pk)
        pk_off.append(pk + start); X_off.append(X); M_off.append(M)
        start += len(ch1)
        bounds.append(start)
        if start >= n_max:
            break
    n_total = start
    bounds = np.array(bounds[:-1])                  # boundaries between files
    pk_off, X_off, M_off = np.concatenate(pk_off), np.concatenate(X_off), np.concatenate(M_off)
    p_off = score(model, X_off, M_off)
    print(f"{scan}: {len(files)} files, {n_total / FS / 3600:.1f} h, offline {len(pk_off)} candidates "
          f"({time.time() - t0:.0f} s)", flush=True)

    # real time: the same 10-s chunks into one stream per setting
    states = [streaming.new_stream("continuous") for _ in SETTINGS]
    found = [[] for _ in SETTINGS]                  # per setting: (peak, reported at, buffer start, match, prob or None)
    to_score = [[] for _ in SETTINGS]               # per setting: (row index, X, M) of windows not identical offline
    times = [[] for _ in SETTINGS]                  # per setting: computing time of each buffer's analysis (s)
    starts = [[] for _ in SETTINGS]                 # per setting: first new sample of each buffer

    def analyse(k, final=False):
        label, ctx, grid = SETTINGS[k]
        streaming.CONT_CONTEXT_S, streaming.CONT_ALIGN_GRID = ctx, grid
        t = time.perf_counter()
        res = streaming.analyse(states[k], final=final)
        if res["buffering"]:
            return
        times[k].append(time.perf_counter() - t)
        starts[k].append(res["start"])
        for i, p in enumerate(res["peaks"]):
            j = match(pk_off, p)
            same = j >= 0 and np.abs(res["X"][i] - X_off[j]).max() < 1e-4
            found[k].append([int(p), states[k]["n"], res["start"], j, p_off[j] if same else None])
            if not same:
                to_score[k].append((len(found[k]) - 1, res["X"][i], res["M"][i]))

    t0 = time.time()
    start = 0
    for f in files:
        ch1, ch2 = load(f)
        ch1, ch2 = ch1[:n_total - start], ch2[:n_total - start]
        for a in range(0, len(ch1), CHUNK):
            for k in range(len(SETTINGS)):
                streaming.add_chunk(states[k], ch1[a:a + CHUNK], ch2[a:a + CHUNK])
                analyse(k)
        start += len(ch1)
        if start >= n_total:
            break
    for k in range(len(SETTINGS)):
        analyse(k, final=True)
    for k in range(len(SETTINGS)):                  # windows that differ from offline: score them
        if to_score[k]:
            rows, X, M = zip(*to_score[k])
            for r, p in zip(rows, score(model, np.stack(X), np.stack(M))):
                found[k][r][4] = float(p)
    print(f"{scan}: real time, {len(SETTINGS)} settings ({time.time() - t0:.0f} s)", flush=True)

    # comparison
    def near_boundary(p):
        return len(bounds) and np.min(np.abs(bounds - p)) < BOUNDARY_S * FS

    keep_off = np.array([not near_boundary(p) for p in pk_off], bool)
    per_scan, diffs, buf_times, delays = [], [], [], {}
    for k, (label, ctx, grid) in enumerate(SETTINGS):
        rows = [r for r in found[k] if not near_boundary(r[0])]
        pk = np.array([r[0] for r in rows])
        matched = np.array([r[3] for r in rows])
        prob = np.array([r[4] for r in rows], float)
        hit = np.zeros(len(pk_off), bool)
        hit[matched[matched >= 0]] = True
        p_rt_of_off = np.full(len(pk_off), np.nan)   # real-time probability of each offline candidate
        p_rt_of_off[matched[matched >= 0]] = prob[matched >= 0]
        det_off = (p_off >= cut) & keep_off
        det_rt = prob >= cut
        missed = keep_off & ~hit
        extra = matched < 0
        det_missed = det_off & ~(p_rt_of_off >= cut)
        det_extra = det_rt & ((matched < 0) | (p_off[np.maximum(matched, 0)] < cut))
        common = keep_off & hit
        p_diff = np.abs(p_off[common] - p_rt_of_off[common])
        per_scan.append({
            "scan": scan, "setting": label, "stitched_s": ctx + 1, "on_2s_grid": grid,
            "hours": round(n_total / FS / 3600, 2), "offline": int(keep_off.sum()), "real_time": len(pk),
            "missed": int(missed.sum()), "extra": int(extra.sum()),
            "missed_pct": 100 * missed.sum() / keep_off.sum(), "extra_pct": 100 * extra.sum() / keep_off.sum(),
            "detected_offline": int(det_off.sum()), "detected_real_time": int(det_rt.sum()),
            "detected_missed": int(det_missed.sum()), "detected_extra": int(det_extra.sum()),
            "detected_missed_pct": 100 * det_missed.sum() / max(1, det_off.sum()),
            "detected_extra_pct": 100 * det_extra.sum() / max(1, det_off.sum()),
            "p_diff_common_max": float(p_diff.max()) if len(p_diff) else 0.0,
            "buffer_time_median_ms": 1e3 * float(np.median(times[k])),
            "buffer_time_p95_ms": 1e3 * float(np.percentile(times[k], 95)),
            "buffer_time_max_ms": 1e3 * float(np.max(times[k])),
            "report_delay_median_s": float(np.median([(r[1] - r[0]) / FS for r in rows])),
            "report_delay_max_s": float(np.max([(r[1] - r[0]) / FS for r in rows])),
        })
        bstart = np.array(starts[k])
        for i in np.where(missed)[0]:
            b = bstart[max(0, np.searchsorted(bstart, pk_off[i], "right") - 1)]
            diffs.append({"scan": scan, "setting": label, "kind": "missed", "time_s": pk_off[i] / FS,
                          "s_after_buffer_start": (pk_off[i] - b) / FS, "p_offline": p_off[i], "p_real_time": None})
        for r, is_extra in zip(rows, extra):
            if is_extra:
                diffs.append({"scan": scan, "setting": label, "kind": "extra", "time_s": r[0] / FS,
                              "s_after_buffer_start": (r[0] - r[2]) / FS, "p_offline": None, "p_real_time": r[4]})
        buf_times += [{"scan": scan, "setting": label, "buffer": i, "seconds": t} for i, t in enumerate(times[k])]
        delays[label] = [(r[1] - r[0]) / FS for r in rows]
    return {"scan": scan, "files": [os.path.basename(f) for f in files], "per_scan": per_scan,
            "diffs": diffs, "buf_times": buf_times, "delays": delays}


# ------------------------------------------------------------------ plots ---
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = ["#84b9f3", "#519ced", "#257de0", "#2370cd", "#1757ac", "#0e3d7e"]   # stitched 1 ... 20 s (ordinal ramp)
MISSED, EXTRA = "#257de0", "#f47230"                          # categorical slots 1, 2


def style(ax, title=None):
    ax.set_facecolor("white")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, color=INK, fontsize=11, loc="left")


def plot_counts(ps, out):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharey="row")
    x = np.arange(len(STITCHED))
    for col, grid in enumerate((False, True)):
        for row, (what, name) in enumerate((("", "candidates"), ("detected_", "detected cells"))):
            ax = axes[row, col]
            d = ps[ps.on_2s_grid == grid]
            for off, (kind, color) in zip((-0.18, 0.18), (("missed", MISSED), ("extra", EXTRA))):
                col_name = f"{what}{kind}_pct"
                means = d.groupby("stitched_s")[col_name].mean().reindex(STITCHED)
                ax.bar(x + off, means.values, width=0.34, color=color, label=f"{kind} (mean of scans)",
                       edgecolor="white", linewidth=2)
                for i, s in enumerate(STITCHED):
                    v = d[d.stitched_s == s][col_name].values
                    ax.scatter(np.full(len(v), x[i] + off), v, s=14, color=INK, zorder=3,
                               label="one scan" if (i == 0 and kind == "missed") else None)
            ax.set_xticks(x, [f"{s} s" for s in STITCHED])
            ax.set_xlabel("stitched from the previous buffer (incl. 1-s tail)", color=INK2, fontsize=9)
            ax.set_ylabel(f"% of offline {name}", color=INK2, fontsize=9)
            style(ax, f"{name.capitalize()} - {'start on the 2-s grid' if grid else 'as specified'}")
            if row == 0 and col == 0:
                ax.legend(frameon=False, fontsize=9, scatterpoints=1)
    fig.suptitle("Continuous laser: real time vs offline, by how much of the previous buffer is stitched in",
                 color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "candidates_vs_offline.png"), dpi=150, facecolor="white")
    plt.close(fig)


def plot_where(df, out):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    bins = np.arange(0, 61, 1)
    for ax, grid in zip(axes, (False, True)):
        for s, color in zip(STITCHED, BLUES):
            label = f"{s} s" + (", 2-s grid" if grid else "")
            v = df[(df.setting == label) & (df.kind == "missed")].s_after_buffer_start
            h, _ = np.histogram(v, bins)
            ax.step(bins[:-1], h, where="post", color=color, linewidth=2, label=f"stitched {s} s")
        ax.set_xlabel("seconds after the first new candidate of the buffer", color=INK2, fontsize=9)
        ax.set_ylabel("missed candidates (all scans)", color=INK2, fontsize=9)
        style(ax, "as specified" if not grid else "start on the 2-s grid")
        ax.set_xlim(0, 60)
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle("Where in the 60-s buffer the missed candidates are", color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "where_in_buffer.png"), dpi=150, facecolor="white")
    plt.close(fig)


def plot_times(bt, out):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, grid in zip(axes, (False, True)):
        data = [1e3 * bt[bt.setting == f"{s} s" + (", 2-s grid" if grid else "")].seconds.values
                for s in STITCHED]
        b = ax.boxplot(data, patch_artist=True, showfliers=False, widths=0.5,
                       medianprops={"color": INK, "linewidth": 1.5})
        for patch, color in zip(b["boxes"], BLUES):
            patch.set_facecolor(color)
            patch.set_edgecolor(INK2)
        ax.set_xticks(range(1, len(STITCHED) + 1), [f"{s} s" for s in STITCHED])
        ax.set_xlabel("stitched from the previous buffer (incl. 1-s tail)", color=INK2, fontsize=9)
        ax.set_ylabel("computing time per 60-s buffer (ms)", color=INK2, fontsize=9)
        style(ax, "as specified" if not grid else "start on the 2-s grid")
    fig.suptitle("Time to analyse one buffer (preprocessing and windows, not the model)", color=INK,
                 fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "buffer_time.png"), dpi=150, facecolor="white")
    plt.close(fig)


def plot_delay(delays, out):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.arange(0, 63, 1)
    for s, color in zip(STITCHED, BLUES):
        v = np.concatenate([d[f"{s} s"] for d in delays])
        h, _ = np.histogram(v, bins)
        ax.step(bins[:-1], h, where="post", color=color, linewidth=2, label=f"stitched {s} s")
    ax.set_xlabel("delay from the peak to its report (s of recording)", color=INK2, fontsize=9)
    ax.set_ylabel("candidates (all scans)", color=INK2, fontsize=9)
    ax.set_xlim(0, 62)
    ax.legend(frameon=False, fontsize=9)
    style(ax, "Delay from a peak to its report: the same for every setting")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "report_delay.png"), dpi=150, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="continuous laser: stitched context vs offline")
    ap.add_argument("scans", nargs="+", help="scan folders with the 2-h .mat recording files")
    ap.add_argument("--hours", type=float, default=10.0)
    ap.add_argument("--out", default=os.path.join("results", "continuous_context"))
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    os.makedirs(args.out, exist_ok=True)

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=min(5, len(args.scans))) as ex:
        results = list(ex.map(run_scan, args.scans, [args.hours] * len(args.scans)))

    ps = pd.DataFrame([r for res in results for r in res["per_scan"]])
    df = pd.DataFrame([r for res in results for r in res["diffs"]],
                      columns=["scan", "setting", "kind", "time_s", "s_after_buffer_start", "p_offline", "p_real_time"])
    bt = pd.DataFrame([r for res in results for r in res["buf_times"]])
    ps.to_csv(os.path.join(args.out, "per_scan.csv"), index=False, float_format="%.4g")
    df.to_csv(os.path.join(args.out, "differences.csv"), index=False, float_format="%.6g")
    bt.to_csv(os.path.join(args.out, "buffer_times.csv"), index=False, float_format="%.6g")
    sums = ps.groupby(["setting", "stitched_s", "on_2s_grid"], sort=False).agg(
        scans=("scan", "count"), hours=("hours", "sum"), offline=("offline", "sum"), real_time=("real_time", "sum"),
        missed=("missed", "sum"), extra=("extra", "sum"), detected_offline=("detected_offline", "sum"),
        detected_missed=("detected_missed", "sum"), detected_extra=("detected_extra", "sum"),
        buffer_time_median_ms=("buffer_time_median_ms", "median"), buffer_time_max_ms=("buffer_time_max_ms", "max"),
        report_delay_median_s=("report_delay_median_s", "median"), report_delay_max_s=("report_delay_max_s", "max"),
    ).reset_index()
    for c in ("missed", "extra"):
        sums[f"{c}_pct"] = 100 * sums[c] / sums.offline
        sums[f"detected_{c}_pct"] = 100 * sums[f"detected_{c}"] / sums.detected_offline
    sums.to_csv(os.path.join(args.out, "summary.csv"), index=False, float_format="%.4g")

    plot_counts(ps, args.out)
    plot_where(df, args.out)
    plot_times(bt, args.out)
    plot_delay([r["delays"] for r in results], args.out)
    with open(os.path.join(args.out, "run_info.txt"), "w") as f:
        f.write(f"compare_continuous_context.py, {time.strftime('%Y-%m-%d %H:%M')}, {time.time() - t0:.0f} s\n")
        f.write(f"hours per scan: {args.hours}; candidates within {BOUNDARY_S} s of a file boundary left out\n")
        for r in results:
            f.write(f"{r['scan']}: {', '.join(r['files'])}\n")
    pd.set_option("display.width", 200)
    print(sums[["setting", "offline", "missed", "extra", "missed_pct", "extra_pct", "detected_offline",
                "detected_missed", "detected_extra", "buffer_time_median_ms", "report_delay_median_s"]]
          .to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"\nsaved in {args.out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
