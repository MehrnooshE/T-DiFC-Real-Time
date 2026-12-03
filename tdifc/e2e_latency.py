"""
End-to-end latency per candidate (the app's Latency tab, page "End to end"): from its peak to it
being shown on the screen.

    end to end = A + B + C   (+ one constant c >= 0 that cannot be measured without the DAQ laptop's
                              clock: the save + sync time of the fastest chunk)

  A  waiting for signal: its peak -> the end of the chunk that reports it (recording time, from the
     time vector; tdifc/app_latency.py)
  B  DAQ -> NAS of that report chunk, beyond the fastest chunk, corrected for clock drift and jumps:
       y = the chunk's NAS modified time (NAS clock) - the end of its data (recording time)
     y = constant + save/sync delay + clock effects. Its lower envelope (the fastest chunk in each
     ENVELOPE_S window) is fitted with a straight line (drift between the NAS clock and the DAQ's
     sample clock) plus one level shift per lasting jump (an envelope change > JUMP_S between two
     neighbouring windows that holds for the next JUMP_HOLD windows; a slowdown that comes back is
     real delay and stays in B). B = y - fit. Shorter than MIN_FIT_S: no fit, B = y - its minimum.
     (BCMM1, 20 h: drift -2.3 ppm and one jump of -0.75 s at 10.87 h; B corrected: median 2 ms,
     max 0.22 s, instead of median 0.84 s, max 1.12 s.)
  C  NAS -> screen of that report chunk: shown (this computer's clock) - its NAS modified time
     converted to this computer's clock with the NAS clock readings (tdifc/nas_app_latency.py),
       C1 = NAS -> data in memory (visibility + polling + read), C2 = in the app (processing +
       scoring + holding + display).

Only report chunks that arrived while the app was waiting for them (live) give end-to-end times;
the B fit uses every chunk read (their NAS times are those of the recording).
"""
import csv

import numpy as np

ENVELOPE_S = 600        # lower envelope: the fastest chunk per 10 min
JUMP_S = 0.1            # an envelope change larger than this between two windows ...
JUMP_HOLD = 2           # ... that holds for this many more windows is a clock jump
MIN_FIT_S = 1800        # below 30 min of chunks: no drift fit


def fit_b(t, y):
    """t: end of each chunk's data (recording s, sorted), y: NAS time - t (s). Returns (fit per chunk,
    drift (s per s), [(jump time s, size s)], note)."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    if len(t) < 2 or t[-1] - t[0] < MIN_FIT_S:
        return np.full(len(y), y.min() if len(y) else 0.0), 0.0, [], \
            f"shorter than {MIN_FIT_S // 60} min: no drift fit, B relative to the fastest chunk"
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


def analyse(app_snap, nas_snap, chunks, cut_off):
    """app_snap: app_latency.snapshot(); nas_snap: nas_app_latency.LOG.snapshot(); chunks: {chunk: (file,
    data start s, data end s)}; cut_off: probability of a detected cell. None if no chunk time is known."""
    rows, cands = app_snap
    files, reads, seen, clock = nas_snap["files"], nas_snap["reads"], nas_snap["seen"], sorted(nas_snap["clock"])
    # every chunk read: its NAS modified time (the last of its fiber files) and the end of its data
    mt = {}
    for k, (_, _, names) in reads.items():
        m = [files[n]["mtime"] for n in names if n in files and files[n].get("mtime") is not None]
        if m and k in chunks:
            mt[k] = max(m)
    if len(mt) < 2:
        return None
    ks = sorted(mt, key=lambda k: chunks[k][2])
    t = np.array([chunks[k][2] for k in ks])
    y = np.array([mt[k] for k in ks]) - t
    fit, drift, jumps, note = fit_b(t, y)
    b = dict(zip(ks, y - fit))
    out = {"b_chunks": {"hours": t / 3600, "y": y - fit.min(), "fit": fit - fit.min(), "B": y - fit},
           "drift": drift, "jumps": jumps, "note": note, "clock_known": bool(clock), "n_chunks": len(ks)}
    # NAS time -> this computer's clock (local folder: the same clock)
    ct, co = np.array([c[0] for c in clock]), np.array([c[1] for c in clock])
    to_mac = (lambda tn: tn - float(np.interp(tn - co[-1], ct, co))) if len(ct) else None
    # per candidate: only report chunks that were live and are shown
    per = []
    for k, t_peak, a, p in cands:
        r = rows.get(k, {})
        if not (seen.get(k, (0, False))[1] and k in b and "shown" in r and "read" in r):
            continue
        row = {"chunk_reported": k, "peak_time_s": t_peak, "probability": p, "detected": int(p >= cut_off),
               "A_s": a, "B_s": float(b[k])}
        if to_mac is not None:
            nas = to_mac(mt[k])
            row.update(C1_s=r["read"] - nas, C2_s=r["shown"] - r["read"], C_s=r["shown"] - nas)
            row["end_to_end_s"] = row["A_s"] + row["B_s"] + row["C_s"]
        per.append(row)
    out["rows"] = per
    for name, sel in (("all", per), ("detected", [r for r in per if r["detected"]])):
        tot = [r["end_to_end_s"] for r in sel if "end_to_end_s" in r]
        out[name] = {"stats": _stats(tot), "hours": np.array([r["peak_time_s"] / 3600 for r in sel if "end_to_end_s" in r]),
                     "s": np.array(tot),
                     "parts": {p: float(np.median([r[p] for r in sel])) for p in ("A_s", "B_s", "C1_s", "C2_s")
                               if sel and all(p in r for r in sel)}}
    return out


CSV_COLS = ["chunk_reported", "peak_time_s", "probability", "detected", "A_s", "B_s", "C1_s", "C2_s", "C_s",
            "end_to_end_s"]


def write_csv(path, a):
    """Per candidate (latency_end_to_end.csv) and, next to it, the B correction per chunk (_chunks.csv)."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_COLS)
        for r in a["rows"]:
            w.writerow([f"{r[c]:.4f}" if isinstance(r.get(c), float) else r.get(c, "") for c in CSV_COLS])
    with open(path.replace(".csv", "_chunks.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["data_end_h", "nas_minus_recording_s", "fit_s", "B_s"])
        bc = a["b_chunks"]
        for h, yy, ff, bb in zip(bc["hours"], bc["y"], bc["fit"], bc["B"]):
            w.writerow([f"{h:.5f}", f"{yy:.4f}", f"{ff:.4f}", f"{bb:.4f}"])
