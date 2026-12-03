"""
Real-time (causal) version of the fusion pipeline's per-file preprocessing
(scan_preprocessing.preprocess_pulsed / preprocess_regular + build_windows).

The recording arrives in 10-s chunks (DiDAQ). The state of the analysis is a plain dict
(new_stream); for every chunk the app calls add_chunk, then analyse, which returns the
candidates that are final (they can no longer change when more data arrives).

  start       nothing is analysed before START_S (60 s) of signal: the laser ON / OFF threshold
              (Otsu) and the pulsed / continuous decision need it.
  pulsed laser (~10 s ON / ~40 s OFF)
              Every chunk is analysed as it arrives. Laser-ON segments are found by Otsu
              thresholding of Ch1 (threshold from the last MODE_WINDOW_S of Ch1, so it follows slow
              drifts; offline: one threshold per file), with the same 5-sample ON/OFF overshoots and
              the same zeroing of pulses shorter than the 2 s background window. A segment is
              analysed only when it is complete (laser OFF again): if the laser is still ON at the
              end of the chunk, the segment waits for the next chunk. Each segment is analysed whole,
              exactly as offline (2 s rolling-median background, 4.5 sigma threshold per 2 s block).
              OFF gaps stay zero.
  continuous laser
              The signal is analysed in 60-s buffers (CONT_BUFFER_S): nothing happens until 60 s of
              new signal has arrived. Each buffer is analysed together with the last 2 s of the
              previous one: CONT_TAIL_S (1 s) whose candidates were left for this buffer, and
              CONT_CONTEXT_S (1 s) before it, for the 2-s background median. Candidates in the last
              CONT_TAIL_S of the buffer are left for the next buffer.
              CONT_ALIGN_GRID: the start of the analysed stretch is moved back to the nearest even
              second of the recording (at most 1 s more signal), as offline: the adaptive threshold
              is set per 2-s block counted from the stretch's start, and a 1-s shift of those blocks
              changes ~17% of the candidates (mostly noise near the threshold; ~3% of detected cells).
              On 50 h of continuous scans (results/continuous_context/FINDINGS.md) this gives 0.5% of
              candidates different from offline and 2 of 2,636 detected cells.
  mode        'auto' decides pulsed / continuous from the last MODE_WINDOW_S of Ch1 with the
              pipeline's is_pulsed test plus two checks a continuous signal fails: the laser-ON runs
              are long (>= 2 s), and the OFF level is dark, far below the ON level (OFF/ON medians <
              MAX_OFF_ON_RATIO). The decision is fixed for the rest of the recording once it has been
              the same for MODE_WINDOW_S (continuous only while the laser light is on, Ch1 median >
              DARK_MV, so a recording that starts dark is not fixed as continuous).
              'pulsed' / 'continuous' force the mode (as the pipeline's pulsed=True / False).

Windows are built exactly as offline: 2,001 samples of the background-subtracted signal
(OFF gaps = 0) centred on the candidate, invalid mask, joint standardization.
"""
import logging

import numpy as np
import pandas as pd

from . import parameters as var
from . import peak_detection as pp
from . import scan_preprocessing as sc

FS = var.fs
BGW = var.background_sliding_window
HALF = sc.WIN_LEN // 2
log = logging.getLogger("stream")


def pulse_regions(df, cutoff):
    """peak_detection.pulse_start_end_index with guards for a stream segment (no ON or
    no OFF edge in it). Zeroes pulses shorter than the background window (+/- 1 s) in df
    (in place, as offline) and returns (starts, stops, ends_on, up_edges): the ON regions
    with the 5-sample overshoots; ends_on = the last region is still ON at the end of df."""
    fs, n = FS, len(df)
    on = (df["Ch1"].to_numpy() > cutoff).astype(np.int8)
    up = np.where(np.diff(on) == 1)[0]
    down = np.where(np.diff(on) == -1)[0]
    for s in up:                                   # short pulses with both edges -> OFF
        e = down[down > s]
        if len(e) and e[0] - s < BGW:
            df.iloc[max(0, s - fs):min(n, e[0] + fs)] = 0
    on = (df["Ch1"].to_numpy() > cutoff).astype(np.int8)
    up = np.where(np.diff(on) == 1)[0]
    down = np.where(np.diff(on) == -1)[0]
    starts = up + sc.ON_OVERSHOOT
    stops = down - sc.OFF_OVERSHOOT
    if n and on[0]:                                # segment starts ON (as offline: region from 0)
        starts = np.insert(starts, 0, 0)
    if n and on[-1]:                               # still ON at the end (as offline: region to len)
        stops = np.append(stops, n)
    return starts, stops, bool(n and on[-1]), up


MAX_OFF_ON_RATIO = 0.25      # pulsed: OFF median / ON median (real pulsed data ~0.003, continuous >= 0.39)
DARK_MV = 100                 # Ch1 median below this: no laser light (dark level ~3-5 mV)


def off_on_ratio(ch1, cutoff):
    """Median of the OFF samples (ch1 <= cutoff) / median of the ON samples; 1.0 if one is missing."""
    on = ch1 > cutoff
    if on.all() or not on.any():
        return 1.0
    hi = float(np.median(ch1[on]))
    return float(np.median(ch1[~on])) / hi if hi > 0 else 1.0


def looks_pulsed(ch1, cutoff=None):
    """The laser is pulsed in this stretch of Ch1: the pipeline's is_pulsed test, long ON runs and a
    dark OFF level."""
    cutoff = float(pp.OtsuThreshold(ch1, bins_num=sc.OTSU_BINS)) if cutoff is None else cutoff
    pulsed, _, _ = sc.is_pulsed(ch1)
    return bool(pulsed and long_on_fraction(ch1, cutoff) >= 0.5 and off_on_ratio(ch1, cutoff) < MAX_OFF_ON_RATIO)


def long_on_fraction(ch1, cutoff):
    """Fraction of ON samples (ch1 > cutoff) that lie in ON runs >= the 2 s background window."""
    on = ch1 > cutoff
    if not on.any():
        return 0.0
    d = np.diff(np.concatenate([[0], on.astype(np.int8), [0]]))
    lens = np.where(d == -1)[0] - np.where(d == 1)[0]
    return float(lens[lens >= BGW].sum() / on.sum())


START_S = 60            # signal needed before anything is analysed (Otsu threshold, mode decision)
MODE_WINDOW_S = 300     # Otsu threshold and pulsed / continuous decision from the last 5 min of Ch1
KEEP_S = 600            # raw signal kept in memory (at least)
MAX_ON_S = 120          # pulsed: a laser-ON segment longer than this is analysed without waiting for its end
CONT_BUFFER_S = 60      # continuous: analyse once this much new signal has arrived
CONT_TAIL_S = 1         # continuous: candidates in the last 1 s of a buffer are left for the next buffer
CONT_CONTEXT_S = 1      # continuous: signal before that tail (for the 2-s background median)
CONT_ALIGN_GRID = True  # continuous: move the stretch's start back onto the 2-s threshold grid (as offline)
SEED_S = max(KEEP_S, MODE_WINDOW_S) + CONT_CONTEXT_S   # raw signal the app hands to seed()


# ------------------------------------------------------------------ state ---
def new_stream(mode="auto"):
    """The state of the real-time analysis. mode: 'auto', 'pulsed' or 'continuous'.
    Sample numbers ('n', 'commit', 'analysed_to', 'offset') count from the start of the recording."""
    assert mode in ("auto", "pulsed", "continuous")
    return {
        "mode_req": mode,          # what was asked for
        "mode": None,              # 'pulsed' / 'continuous' (None before the first analysis)
        "otsu": None,              # laser ON / OFF threshold of Ch1 (mV)
        "mode_fixed": False,       # auto: the decision no longer changes
        "verdict": None,           # auto: the latest decision ...
        "verdict_since": 0,        # ... and the sample since which it has been the same
        "raw1": np.empty(0),       # raw Ch1 / Ch2 kept in memory
        "raw2": np.empty(0),
        "sig1": np.empty(0),       # background-subtracted Ch1 / Ch2 (OFF gaps = 0), for the windows
        "sig2": np.empty(0),
        "offset": 0,               # sample number of raw1[0]
        "n": 0,                    # samples received
        "commit": 0,               # candidates before this sample are final (reported)
        "analysed_to": 0,          # samples received at the last analysis
        "on_samples": 0,           # laser-ON samples analysed (denominator of the rates)
        "new_on": [],              # laser-ON regions (start, end samples) analysed by the last analyse()
    }


def add_chunk(st, ch1, ch2):
    """Append a chunk of raw Ch1 / Ch2 to the stream."""
    ch1 = np.asarray(ch1, np.float64).ravel()
    ch2 = np.asarray(ch2, np.float64).ravel()
    assert len(ch1) == len(ch2)
    st["raw1"] = np.concatenate([st["raw1"], ch1])
    st["raw2"] = np.concatenate([st["raw2"], ch2])
    st["sig1"] = np.concatenate([st["sig1"], np.zeros(len(ch1))])
    st["sig2"] = np.concatenate([st["sig2"], np.zeros(len(ch1))])
    st["n"] += len(ch1)


def seed(st, raw1, raw2, start, commit, on_samples):
    """Continue after the saved data was analysed offline (app started during an experiment).
    raw1 / raw2: the raw signal from sample `start` to the end of the saved data (context for the
    background, the Otsu threshold and the mode decision); candidates before `commit` were already
    reported; on_samples: laser-ON samples analysed so far."""
    st["raw1"] = np.asarray(raw1, np.float64).copy()
    st["raw2"] = np.asarray(raw2, np.float64).copy()
    st["sig1"] = np.zeros(len(st["raw1"]))
    st["sig2"] = np.zeros(len(st["raw1"]))
    st["offset"] = int(start)
    st["n"] = int(start) + len(st["raw1"])
    st["commit"] = int(commit)
    st["analysed_to"] = int(commit)
    st["on_samples"] = int(on_samples)


# --------------------------------------------------------------- analysis ---
def analyse(st, final=False):
    """Analyse what can be analysed now. final=True: the recording has ended, analyse everything.
    Returns dict(peaks (sample numbers), raw, X, M (windows), edge, mode, otsu, start, stop (the
    newly finalized samples), on_samples, on_regions (the laser-ON samples analysed now, as
    (start, end)), buffering). buffering=True: nothing was analysed because
    more signal is needed (the first START_S, or a continuous buffer not full yet)."""
    start = st["commit"]
    st["new_on"] = []
    if st["n"] < START_S * FS and not final:
        return _result(st, start, [], buffering=True)
    mode = _decide_mode(st)
    if mode != st["mode"]:
        log.info("laser mode: %s (Otsu threshold %.1f)", mode, st["otsu"])
        st["mode"] = mode
    if mode == "pulsed":
        peaks = _analyse_pulsed(st, final)
    else:
        peaks = _analyse_continuous(st, final)
    if peaks is None:
        return _result(st, start, [], buffering=(mode == "continuous"))
    st["analysed_to"] = st["n"]
    out = _result(st, start, peaks)
    _trim(st)
    return out


def _analyse_pulsed(st, final):
    """Analyse the complete laser-ON segments after the last commit; a segment still ON at the
    newest sample waits for the next chunk. Returns the new candidates, or None (too little signal)."""
    a, b = st["commit"], st["n"]
    if b - a < BGW and not final:
        return None
    df = _segment(st, a, b)
    starts, stops, ends_on, up = pulse_regions(df, st["otsu"])
    regions = list(zip(starts, stops))
    unfinished = None                                  # the ON segment still going at the newest sample
    too_long = False                                   # ... and ON far too long for pulsing
    if ends_on and not final and regions:
        unfinished = regions.pop()
        if len(df) - unfinished[0] > MAX_ON_S * FS:    # analyse it now, up to the last second
            regions.append((unfinished[0], len(df) - CONT_TAIL_S * FS))
            unfinished, too_long = None, True
    peaks, last_end = [], None
    for s, e in regions:
        s, e = int(s), int(e)
        if e - s < BGW:                                # shorter than the background window -> OFF
            continue
        bs1, bs2, pk, _ = _preprocess(df[s:e])
        st["sig1"][a + s - st["offset"]:a + e - st["offset"]] = np.asarray(bs1)
        st["sig2"][a + s - st["offset"]:a + e - st["offset"]] = np.asarray(bs2)
        peaks.extend(int(p) + a + s for p in np.asarray(pk, int))
        st["on_samples"] += e - s
        st["new_on"].append((a + s, a + e))
        last_end = e
    if final:
        new_commit = b
    elif too_long:
        new_commit = b - CONT_TAIL_S * FS
    elif unfinished is not None:
        # stop just before the unfinished segment (on an OFF sample); it is analysed whole later
        first_on = [u for u in up if u + sc.ON_OVERSHOOT == unfinished[0]]
        new_commit = a + (first_on[0] if first_on else int(unfinished[0]))
    else:
        # past the last analysed segment, or up to 2 s before the newest sample when only OFF
        # signal followed (a pulse starting there is caught at the next chunk)
        done = a + last_end + sc.OFF_OVERSHOOT + 1 if last_end is not None else a
        new_commit = max(done, b - 2 * FS)
    st["commit"] = max(st["commit"], int(new_commit))
    return sorted(peaks)


def _analyse_continuous(st, final):
    """Analyse once CONT_BUFFER_S of new signal has arrived: the new signal plus the last
    CONT_TAIL_S + CONT_CONTEXT_S of the previous buffer. Candidates from the last commit (the start
    of the previous buffer's tail) to CONT_TAIL_S before the newest sample are final.
    Returns the new candidates, or None while the buffer fills."""
    n, commit = st["n"], st["commit"]
    if not final and n - st["analysed_to"] < CONT_BUFFER_S * FS:
        return None
    a = commit - CONT_CONTEXT_S * FS                       # previous tail + the context before it
    if CONT_ALIGN_GRID:
        a -= a % (2 * FS)                                  # back onto the 2-s grid of the recording
    a = max(st["offset"], a)
    if n - a < BGW:
        return None
    bs1, bs2, pk, _ = _preprocess(_segment(st, a, n))
    end = n if final else n - CONT_TAIL_S * FS
    pk = np.asarray(pk, int) + a
    peaks = sorted(int(p) for p in pk if commit <= p < end)
    # background-subtracted signal around these candidates (their +/- 0.5 s windows) from this buffer
    lo, hi = max(a, commit - HALF), min(n, end + HALF + 1)
    st["sig1"][lo - st["offset"]:hi - st["offset"]] = np.asarray(bs1)[lo - a:hi - a]
    st["sig2"][lo - st["offset"]:hi - st["offset"]] = np.asarray(bs2)[lo - a:hi - a]
    st["on_samples"] += end - commit
    st["new_on"].append((commit, end))
    st["commit"] = end
    return peaks


def _decide_mode(st):
    """Otsu threshold from the last MODE_WINDOW_S of Ch1; with mode 'auto', also pulsed or continuous."""
    recent = st["raw1"][max(0, st["n"] - MODE_WINDOW_S * FS - st["offset"]):]
    st["otsu"] = float(pp.OtsuThreshold(recent, bins_num=sc.OTSU_BINS))
    if st["mode_req"] != "auto":
        return st["mode_req"]
    if st["mode_fixed"]:
        return st["mode"]
    verdict = "pulsed" if looks_pulsed(recent, st["otsu"]) else "continuous"
    if verdict != st["verdict"]:
        st["verdict"], st["verdict_since"] = verdict, st["n"]
    if st["n"] - st["verdict_since"] >= MODE_WINDOW_S * FS and (
            verdict == "pulsed" or float(np.median(recent)) > DARK_MV):
        st["mode_fixed"] = True
        log.info("laser mode fixed for the rest of the recording: %s (the same for %d min)",
                 verdict, MODE_WINDOW_S // 60)
    return verdict


def _result(st, start, peaks, buffering=False):
    """The output of analyse: the candidates' windows from the background-subtracted signal."""
    peaks = np.asarray(peaks, int)
    if len(peaks):
        raw, X, M = sc.build_windows(st["sig1"], st["sig2"], peaks - st["offset"])
        edge = sc.edge_distance_ms(M) <= sc.EDGE_MS
    else:
        raw = np.empty((0, 2, sc.WIN_LEN), np.float32)
        X = np.empty((0, 2, sc.WIN_LEN), np.float32)
        M = np.empty((0, sc.WIN_LEN), bool)
        edge = np.empty(0, bool)
    return {"peaks": peaks, "raw": raw, "X": X, "M": M, "edge": edge, "mode": st["mode"],
            "otsu": st["otsu"], "start": start, "stop": st["commit"], "on_samples": st["on_samples"],
            "on_regions": list(st["new_on"]), "buffering": buffering}


def _segment(st, a, b):
    """Raw signal of samples a .. b as the DataFrame the pipeline's functions take (a copy)."""
    ra, rb = a - st["offset"], b - st["offset"]
    return pd.DataFrame({"Ch1": st["raw1"][ra:rb].copy(), "Ch2": st["raw2"][ra:rb].copy()})


def _preprocess(df):
    return pp.PreProcessing(df, FS, BGW, var.rel_thresh, var.min_peak, var.max_peak, var.prominence_factor)


def _trim(st):
    """Drop old signal (keeps what the next analysis and the mode decision need)."""
    keep_from = min(st["commit"] - (CONT_CONTEXT_S + 2) * FS - 2 * HALF, st["n"] - max(KEEP_S, MODE_WINDOW_S) * FS)
    cut = keep_from - st["offset"]
    if cut > 60 * FS:
        for k in ("raw1", "raw2", "sig1", "sig2"):
            st[k] = st[k][cut:]
        st["offset"] += cut
