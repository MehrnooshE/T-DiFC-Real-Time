"""
App -> screen latency (the app's Latency tab, page "App → screen"): from a chunk's data in memory
to its result on the screen, and how long each candidate waits for the signal it needs.

Every time is this computer's clock (time.time()), so no clock offset is involved:

  per chunk (real-time analysis; a file fed in slices is not timed)
    read       its data is in memory (the end of the read timed on the NAS -> app page)
    analysed   streaming.analyse returned: background removal, threshold, candidates, windows
    scored     the model has scored its candidates (none: at once), the trace points are made
               and the candidates written to candidates.csv
    queued     handed to the window; a chunk held while the analysis waits for more signal (the
               first minute; continuous laser: the 60-s buffer) is handed over with the buffer
    refresh    the window takes it from the queue (it looks every GUI_REFRESH_MS, 100 ms)
    shown      the window has applied it and redrawn the plots (Qt paints them in this step; the
               display shows them at its next refresh, <= 1 frame, not measured)

  parts:  processing = analysed - read, scoring = scored - analysed, holding = queued - scored,
          display = shown - queued (= wait for the refresh + redraw)

  per candidate
    wait       recording time from the peak to the end of the chunk with which it is reported
               (pulsed: the laser-ON segment ended; continuous: the 60-s buffer was full);
               from sample numbers, no clock

Only chunks that arrived while the app was waiting for them ("live", as on the NAS -> app page)
are counted: chunks saved before the app reached them are analysed back to back and queue up.
"""
import csv
import threading
import time

import numpy as np

_lock = threading.Lock()
_chunks = {}        # chunk -> {"read": t, "analysed": t, "scored": t, "queued": t, "refresh": t, "shown": t,
                    #           "n_candidates": n}
_cands = []         # (chunk reported, peak time (s of recording), wait (s of recording), probability)

STEPS = ("read", "analysed", "scored", "queued", "refresh", "shown")
PARTS = (("processing", "read", "analysed"), ("scoring", "analysed", "scored"),
         ("holding", "scored", "queued"), ("display", "queued", "shown"))


def mark(chunk, step, t=None, **extra):
    """The chunk has reached this step now (or at t)."""
    t = time.time() if t is None else t
    with _lock:
        row = _chunks.setdefault(chunk, {})
        row.setdefault(step, t)            # the first time counts (a chunk is shown once)
        row.update(extra)


def candidates(chunk, peak_times_s, report_end_s, probs):
    """Candidates reported with this chunk: their peak times and the end of the signal analysed."""
    with _lock:
        _cands.extend((chunk, float(t), report_end_s - float(t), float(p)) for t, p in zip(peak_times_s, probs))


def snapshot():
    with _lock:
        return {k: dict(v) for k, v in _chunks.items()}, list(_cands)


def _stats(v):
    v = np.asarray(v, float)
    if not len(v):
        return {"n": 0}
    return {"n": len(v), "median": float(np.median(v)), "p95": float(np.percentile(v, 95)), "max": float(v.max())}


def analyse(snap, chunks, live):
    """snap: snapshot(); chunks: {chunk: (file, data start s, data end s)}; live: {chunk: True if the
    app was waiting for it}. Returns per part dict(idx, hours, ms, stats), 'wait' (per candidate, s),
    'rows' (per chunk, for the CSV), or None if no chunk is complete yet."""
    rows_by_chunk, cands = snap
    done = sorted(k for k, r in rows_by_chunk.items() if all(s in r for s in STEPS) and k in chunks)
    if not done:
        return None
    use = [k for k in done if live.get(k)]
    out = {"n_done": len(done), "n_live": len(use), "last": done[-1]}
    if not use:                            # no live chunk (e.g. a finished recording): all of them
        use = done
    rows = []
    for k in done:
        r = rows_by_chunk[k]
        row = {"chunk": k, "data_end_s": chunks[k][2], "live": int(bool(live.get(k))),
               "n_candidates": r.get("n_candidates", 0), **{s: r[s] for s in STEPS}}
        for name, a, b in PARTS:
            row[f"{name}_ms"] = (r[b] - r[a]) * 1e3
        row["refresh_wait_ms"] = (r["refresh"] - r["queued"]) * 1e3
        row["redraw_ms"] = (r["shown"] - r["refresh"]) * 1e3
        rows.append(row)
    by = {r["chunk"]: r for r in rows}
    for name, _, _ in PARTS:
        ms = np.array([by[k][f"{name}_ms"] for k in use])
        out[name] = {"idx": use, "hours": np.array([chunks[k][2] / 3600 for k in use]), "ms": ms, "stats": _stats(ms)}
    out["display"]["parts"] = {p: float(np.median([by[k][f"{p}_ms"] for k in use])) for p in ("refresh_wait", "redraw")}
    keep = set(use)
    c = [x for x in cands if x[0] in keep]
    out["wait"] = {"hours": np.array([x[1] / 3600 for x in c]), "s": np.array([x[2] for x in c]),
                   "stats": _stats([x[2] for x in c])}
    # total in the app per candidate: its wait for signal + read -> shown of the chunk that reported it
    total = [x[2] + (by[x[0]]["shown"] - by[x[0]]["read"]) for x in c]
    out["total"] = _stats(total)
    out["rows"], out["cands"] = rows, c
    return out


CSV_COLS = ["chunk", "data_end_s", "live", "n_candidates", "read", "analysed", "scored", "queued", "refresh",
            "shown", "processing_ms", "scoring_ms", "holding_ms", "display_ms", "refresh_wait_ms", "redraw_ms"]


def write_csv(path, a):
    """Per-chunk table (times: epoch s, this computer's clock) and, next to it (<name>_candidates.csv),
    the wait of every candidate counted."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_COLS)
        for r in a["rows"]:
            w.writerow([f"{r[c]:.6f}" if c in STEPS else (f"{r[c]:.3f}" if isinstance(r[c], float) else r[c])
                        for c in CSV_COLS])
    with open(path.replace(".csv", "_candidates.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["chunk_reported", "peak_time_s", "wait_s", "probability"])
        for k, t, wait, p in a["cands"]:
            w.writerow([k, f"{t:.4f}", f"{wait:.3f}", f"{p:.4f}"])
