"""
End-to-end latency per candidate (the app's Latency tab, page "End to end"): from its peak to it
being shown on the screen.

    end to end = A + B + C   (+ one constant c >= 0 that cannot be measured without the DAQ laptop's
                              clock: the save + sync time of the fastest chunk)

  A  waiting for signal: its peak -> the end of the chunk that reports it (recording time, from the
     time vector; tdifc/app_latency.py)
  B  DAQ -> NAS of that report chunk, as on the DAQ laptop -> NAS page: the time it is complete on
     the NAS (the last write of its last fiber file, NAS clock; this includes the copy by the sync
     tool) - the end of its data (recording time), corrected for clock drift and jumps:
        y = NAS complete - end of the data = constant + save/sync delay + clock effects.
     Its lower envelope (the fastest chunk in each ENVELOPE_S window) is fitted with a straight line
     (drift between the NAS clock and the DAQ's sample clock) plus one level shift per lasting jump
     (an envelope change > JUMP_S between two neighbouring windows that holds for the next JUMP_HOLD
     windows; a slowdown that comes back is real delay and stays in B). B = y - fit. Shorter than
     MIN_FIT_S: no fit, B = y - its minimum. (BCMM1, 20 h: drift -2.3 ppm and one jump of -0.75 s
     at 10.87 h; B corrected: median 2 ms, max 0.22 s, instead of median 0.84 s, max 1.12 s.)
  C  NAS -> screen of that report chunk: shown (this computer's clock) - its NAS modified time
     converted to this computer's clock with the NAS clock readings (tdifc/nas_app_latency.py),
       C1 = NAS -> data in memory: visibility, polling, read (as on the NAS -> app page; with the
            short step between the app finding the chunk and starting to read it),
       C2 = in the app: processing, scoring, holding, display (as on the App -> screen page).

Live candidates (report chunk arrived while the app was waiting for it): total = A + B + C.
Saved-data candidates (the chunk was saved before the app read it, e.g. a finished recording):
visibility and polling cannot be measured (they need the app to be waiting while the file arrives),
so their total = A + B + read + processing + scoring + holding + display. The B fit uses every chunk read.
"""
import csv

import numpy as np

ENVELOPE_S = 600        # lower envelope: the fastest chunk per 10 min
JUMP_S = 0.1            # an envelope change larger than this between two windows ...
JUMP_HOLD = 2           # ... that holds for this many more windows is a clock jump
MIN_FIT_S = 1800        # below 30 min of chunks: no drift fit
STEPS = ("read", "analysed", "scored", "queued", "shown")      # app_latency steps a report chunk needs


def fit_b(t, y):
    """t: end of each chunk's data (recording s, sorted), y: NAS time - t (s). Returns (fit per chunk,
    drift (s per s), [(jump time s, size s)], note)."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    if len(t) < 2 or t[-1] - t[0] < MIN_FIT_S:
        return np.full(len(y), y.min() if len(y) else 0.0), 0.0, [], \
            f"shorter than {MIN_FIT_S // 60} min: no drift fit, relative to the fastest chunk"
    w = ((t - t[0]) // ENVELOPE_S).astype(int)
    idx = np.array([np.flatnonzero(w == k)[np.argmin(y[w == k])] for k in np.unique(w)])
    te, ye = t[idx], y[idx]                            # the fastest chunk per window
    jumps = []
    for a in range(len(idx) - 1):
        dy = ye[a + 1] - ye[a]
        after = ye[a + 1:a + 2 + JUMP_HOLD]
        if abs(dy) > JUMP_S and np.all(np.abs(after - ye[a + 1]) < JUMP_S / 2):    # a lasting level shift
            d = np.diff(y[idx[a]:idx[a + 1] + 1]) * np.sign(dy)                    # where, chunk by chunk
            jumps.append(t[idx[a] + int(np.argmax(d)) + 1])
    cols = lambda tt: np.column_stack([np.ones(len(tt)), tt - t[0]] + [tt >= tj for tj in jumps])  # noqa: E731
    ref = ye[0]                                        # y is ~1.8e9 s (an epoch time): fit around it, not on it
    coef = np.linalg.lstsq(cols(te), ye - ref, rcond=None)[0]
    note = (f"drift {coef[1] * 1e6:+.2f} ppm ({coef[1] * 3600e3:+.1f} ms per hour)"
            + "".join(f"; jump {s * 1e3:+.0f} ms at {tj / 3600:.2f} h" for tj, s in zip(jumps, coef[2:])))
    return ref + cols(t) @ coef, float(coef[1]), list(zip(jumps, coef[2:])), note


def _stats(v):
    v = np.asarray(v, float)
    return {"n": len(v), "median": float(np.median(v)), "p95": float(np.percentile(v, 95)), "max": float(v.max())} \
        if len(v) else {"n": 0}


PARTS = ("A_s", "B_s", "C1_s", "visibility_s", "polling_s", "read_s", "C2_s", "processing_s", "scoring_s",
         "holding_s", "display_s")
# the parts that add up to the total (bar chart and pie charts), in the order of the chain
LEAVES = ("A_s", "B_s", "visibility_s", "polling_s", "read_s", "processing_s", "scoring_s", "holding_s",
          "display_s")


def means(rows, parts=LEAVES):
    """{part: (mean s, half-width of its 95 % confidence interval s, n)} over the rows that have it
    (normal approximation: 1.96 x standard deviation / sqrt(n)). Means, unlike medians, add up to the
    mean total."""
    out = {}
    for p in parts:
        v = np.array([r[p] for r in rows if p in r], float)
        if len(v):
            ci = 1.96 * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0
            out[p] = (float(v.mean()), float(ci), len(v))
    return out


def analyse(app_snap, nas_snap, chunks, cut_off):
    """app_snap: app_latency.snapshot(); nas_snap: nas_app_latency.LOG.snapshot(); chunks: {chunk: (file,
    data start s, data end s)}; cut_off: probability of a detected cell. None if fewer than two chunks
    with NAS times are known."""
    rows, cands = app_snap
    files, reads, seen, clock = nas_snap["files"], nas_snap["reads"], nas_snap["seen"], sorted(nas_snap["clock"])
    visible = nas_snap["visible"]
    # every chunk read: the time it is complete on the NAS (its last fiber file) and the end of its data
    done = {}
    for k, (_, _, names) in reads.items():
        f = [files[n] for n in names if n in files]
        if k in chunks and f and all(x.get("mtime") is not None for x in f):
            done[k] = max(x["mtime"] for x in f)
    if len(done) < 2:
        return None
    ks = sorted(done, key=lambda k: chunks[k][2])
    t = np.array([chunks[k][2] for k in ks])
    y = np.array([done[k] for k in ks]) - t
    fit, drift, jumps, note = fit_b(t, y)
    bb = dict(zip(ks, y - fit))
    out = {"b_chunks": {"hours": t / 3600, "y": y - fit.min(), "fit": fit - fit.min(), "B": y - fit},
           "drift": drift, "jumps": jumps, "note": note, "clock_known": bool(clock), "n_chunks": len(ks)}
    # NAS time -> this computer's clock (local folder: the same clock)
    ct, co = np.array([c[0] for c in clock]), np.array([c[1] for c in clock])
    to_mac = (lambda tn: tn - float(np.interp(tn - co[-1], ct, co))) if len(ct) else None
    per = []
    for k, t_peak, a, p in cands:
        r = rows.get(k, {})
        if k not in bb or not all(s in r for s in STEPS) or k not in reads:
            continue
        live = bool(seen.get(k, (0, False))[1])
        row = {"chunk_reported": k, "peak_time_s": t_peak, "probability": p, "detected": int(p >= cut_off),
               "live": int(live), "A_s": a, "B_s": float(bb[k]), "read_s": reads[k][1] - reads[k][0],
               "processing_s": r["analysed"] - r["read"], "scoring_s": r["scored"] - r["analysed"],
               "holding_s": r["queued"] - r["scored"], "display_s": r["shown"] - r["queued"],
               "C2_s": r["shown"] - r["read"]}
        if live:
            if to_mac is not None:
                nas = to_mac(done[k])
                row.update(C1_s=r["read"] - nas, C_s=r["shown"] - nas)
                row["total_s"] = row["A_s"] + row["B_s"] + row["C_s"]
                if k in visible:              # C1 = NAS -> in memory, its parts (as on the NAS -> app page)
                    row.update(visibility_s=visible[k] - nas, polling_s=seen[k][0] - visible[k])
        else:                                 # saved data: everything but visibility and polling
            row["total_s"] = row["A_s"] + row["B_s"] + row["read_s"] + row["C2_s"]
        per.append(row)
    out["rows"] = per
    for group in ("live", "saved"):
        g = [r for r in per if r["live"] == (group == "live") and "total_s" in r]
        for name, sel in (("all", g), ("detected", [r for r in g if r["detected"]])):
            out[f"{group}_{name}"] = {
                "stats": _stats([r["total_s"] for r in sel]), "hours": np.array([r["peak_time_s"] / 3600 for r in sel]),
                "s": np.array([r["total_s"] for r in sel]),
                "parts": {p: float(np.median([r[p] for r in sel if p in r])) for p in PARTS if any(p in r for r in sel)},
                "means": means(sel)}
    return out


CSV_COLS = ["chunk_reported", "peak_time_s", "probability", "detected", "live", "A_s", "B_s",
            "C1_s", "visibility_s", "polling_s", "read_s", "C2_s", "processing_s", "scoring_s", "holding_s",
            "display_s", "C_s", "total_s"]


def write_csv(path, a):
    """Per candidate (latency_end_to_end.csv; total_s = A + B + C live, A + B + read + C2 for saved data)
    and, next to it, B per chunk (_chunks.csv)."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_COLS)
        for r in a["rows"]:
            w.writerow([f"{r[c]:.4f}" if isinstance(r.get(c), float) else r.get(c, "") for c in CSV_COLS])
    with open(path.replace(".csv", "_chunks.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["data_end_h", "nas_complete_minus_recording_s", "fit_s", "B_s"])
        bc = a["b_chunks"]
        for row in zip(bc["hours"], bc["y"], bc["fit"], bc["B"]):
            w.writerow([f"{row[0]:.5f}"] + [f"{v:.4f}" for v in row[1:]])
