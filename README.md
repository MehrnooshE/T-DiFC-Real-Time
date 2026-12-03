# t-DiFC-Real-Time

Real-time peak (CTC) detection for t-DiFC with the time + spectral **`fusion_lr1e-4_wd_ls`** classifier of the t-DiFC clearance-cohort pipeline (`t-DiFC-clearance cohort/fusion_lr1e-4_wd_ls_pipeline`), **retrained in PyTorch** (no TensorFlow / Keras). The app watches the DiDAQ output folder, preprocesses the signal as it arrives exactly as the pipeline does, scores every peak candidate with the 5-seed ensemble and shows the live trace, the barcode of detected peaks and the 1-s window of any candidate.

The folder is standalone: the code, the labeled training data, the trained model and the Python environment are all in it. Nothing outside it is imported or read (except the recordings the app watches).

## Layout

```
├── tdifc_app.py               the real-time app (GUI), run from the terminal
├── tdifc_app_desktop.py       the same app with a start-up window, for the macOS app (see Desktop app)
├── tdifc_app_desktop.spec     PyInstaller recipe of "t-DiFC Live v10.app"
├── build_mac.sh               builds dist/t-DiFC Live v10.app and the zip to share
├── requirements-build.txt     extra packages for the build (PyInstaller)
├── train_fusion_torch.py      trains the 5 seeds in PyTorch -> models/
├── evaluate_fusion_torch.py   val / test metrics at the 0.6 cut-off; comparison with the Keras seeds
├── check_streaming.py         real-time vs offline preprocessing on a recorded file
├── simulate_acquisition.py    replays a recorded scan as DiDAQ 10 s chunks (test the app without the DAQ)
├── latency_report.py          latency DAQ -> window, stage by stage (from tdifc_app.py --latency)
├── tdifc/                     library
│   ├── parameters.py          sampling rate, peak-detection parameters, cut-off (copied from the pipeline)
│   ├── peak_detection.py      Otsu, laser-ON segments, background removal, peak detection (verbatim copy)
│   ├── signal_functions.py    ALS baseline + Ch2 scaling for the spectral input (verbatim copy, trimmed)
│   ├── scan_preprocessing.py  per-file preprocessing and windowing (copy of full_scan_preprocessing.py)
│   ├── spectral.py            spectral input: centre spectrum, standardizer (copy of fusion_model.py, no TF)
│   ├── model.py               PyTorch architecture; FusionEnsemble (loads and scores)
│   ├── streaming.py           causal (real-time) version of the preprocessing
│   ├── latency.py             timing log of tdifc_app.py --latency (file times, NAS clock probe)
│   ├── nas_latency.py         DAQ laptop -> NAS latency from the chunk files (the window's Latency tab)
│   ├── nas_app_latency.py     NAS -> app latency: watcher, NAS clock, analysis (Latency tab)
│   ├── app_latency.py         App -> screen latency: processing, holding, display, waiting (Latency tab)
│   ├── e2e_latency.py         end-to-end latency per candidate, B drift / jump correction (Latency tab)
│   ├── metrics.py             metrics, scan-level bootstrap (copy of common.py)
│   └── paths.py               folder paths, split loading
├── data/
│   ├── train-val-test/Joint-Standardization-Augmented/   labeled windows (copy of the pipeline's splits)
│   └── train-val-test-als-cache/                         their ALS windows (rebuilt if deleted, ~4 min)
├── models/
│   ├── fusion_lr1e-4_wd_ls_torch.pt     the 5 seeds + spectral standardizer + cut-off (what the app loads)
│   ├── training_history.csv             per-epoch train / val BCE and lr; restored epoch flagged
│   ├── predictions_{val,test}.csv       per-seed and 5-seed mean probabilities
│   ├── metrics_at_0.6.csv               Table S2 for the PyTorch model
│   ├── torch_vs_keras.csv               PyTorch vs Keras metrics and agreement
│   └── keras_reference/                 the Keras model's predictions / metrics / history (for comparison)
├── results/<exp_name>/        written by the app: candidates.csv, summary.json
├── logs/                      output of the training, evaluation and streaming checks
├── requirements.txt
└── t-difc-rt-env/             Python environment (not code; recreate any time, see Setup)
```

## Setup

Python 3.11 and `requirements.txt` (NumPy, SciPy, pandas, scikit-learn, tqdm, PyTorch, pyqtgraph, PyQt6). The environment `t-difc-rt-env/` is already created in this folder. To recreate it:

```
cd t-DiFC-Real-Time
/path/to/python3.11 -m venv t-difc-rt-env      # e.g. ~/miniconda3/bin/python3.11
t-difc-rt-env/bin/python -m pip install -r requirements.txt
```

Activate it in every new terminal: `source t-difc-rt-env/bin/activate`, or call `t-difc-rt-env/bin/python` directly.

## Running the app

```
cd t-DiFC-Real-Time
source t-difc-rt-env/bin/activate
python tdifc_app.py --save_dir "/Volumes/Public/Jane/Balbc MM" --exp_name "250723-BCMM1_MM-CFSE"
```

`--save_dir` is the folder that contains `<exp_name>/F1/`, `F2/`, … as DiDAQ writes them: `<exp_name>/F<k>/<exp_name>_F<k>_<n>.mat`, n = 1, 2, …, each a 10 s chunk with `data` (samples × channels, mV) and `time`. Ch1 and Ch2 are the first two columns of F1, F2, … joined in fiber order. Both layouts are recognized from the first chunk: both channels in F1, or Ch1 in F1 and Ch2 in F2 (`--n_fibers` forces it). Chunks already in the folder when the app starts are analysed first as by the offline pipeline (see *Data saved before the app started* below; 4 h take about half a minute), then new ones are analysed in real time, picked up within 1 s. The folder is polled, so a NAS share works (macOS: Finder → Go → Connect to Server → `smb://129.10.224.25/Public`, mounted at `/Volumes/Public`). A missing chunk is skipped after 60 s if later chunks exist; times always follow DiDAQ's `time` vector.

**Any folder of .mat files** (`tdifc_app.py` and the desktop app): the data folder does not need the DiDAQ layout. If it has no `F1/<name>_F1_<n>.mat` chunks, the app reads the folder's own `.mat` files (or those in its `F1` folder) in the order of their names, with the numbers sorted as numbers (`x_2` before `x_10`). Any naming works: `exp_1.mat, exp_2.mat, ...`, `exp_1_F1.mat, ...`, `exp_F1_1.mat, ...`, or one long file without a number. Files with an `F2` tag next to the `F1` ones give Ch2, as in the DiDAQ layout. Only the files with the most common name are used; others (e.g. `notes.mat`) are listed as not used in the start-up window and the log. Files that appear while the app runs are added at the end. From the terminal: `python tdifc_app.py --folder "/path/to/folder"` (or `tdifc_app_desktop.py`); in the desktop app, pick the folder in the start-up window.

**Ch1 in F1, Ch2 in F2**: with *Fiber folders* = `auto`, Ch1 and Ch2 come from F1 if its files have two columns, else Ch2 comes from the matching F2 file. With `2`, Ch1 is the first column of the F1 file and Ch2 the first column of the F2 file, also when the F1 files have more columns. This works for DiDAQ folders and for `F1/` and `F2/` folders with any file names (F2 files with the same name without the F1/F2 tag, else in the same order).

**Laser mode** (`--mode auto`): pulsed needs, besides the pipeline's test, long laser-ON runs and a dark OFF level (OFF median below 25% of the ON median; real pulsed data ~0.3%, a decaying continuous signal 40-100%). The decision is fixed for the rest of the recording once it has stayed the same for 5 min, so a continuous recording is no longer treated as pulsed for stretches of its slow decay.

**Signal y range**: if the signal in the first 30 s goes above the y maximum (2500 mV by default), the trace's limit becomes that maximum + 200 mV (`Y_AUTO_SECS`, `Y_AUTO_MARGIN`).

**Files longer than 10 s** (e.g. the 10-s chunks stitched into one file, named `<exp_name>_F1_1.mat` in `F1/`) are handled too. In `real-time` mode such a file is fed to the real-time algorithm in 10-s slices, as if DiDAQ had written it chunk by chunk (same candidates and probabilities as the 10-s chunks; pause works between slices). In the offline modes it is cut into the usual 2-h blocks. A gap inside a file's `time` vector (a step of more than 50 ms, e.g. a DAQ pause in stitched data) starts a new stretch with its own start time, so every peak keeps its recording time; a time vector that runs backwards is logged and the clock is continued. A file that cannot be used (no `data` variable, a MATLAB v7.3 file, only one channel) is skipped as a missing chunk; the reason is logged and shown in red in the status box. A file that is not usable *yet* (still 0 bytes, still growing, not yet a complete .mat file, or a passing file-server error such as EIO) is tried again for up to 2 min (`NOT_READY_TIMEOUT_SECS`) before it is skipped: right after the sync tool creates a chunk, the Mac's SMB client can report it as 0 bytes for several seconds (scan 261118-ScBgMM55 D50 skipped 10 chunks this way, which were complete on the NAS, because the reader gave up after 5 s).

**Analysis mode** (`--analysis`), i.e. what happens to the data already saved when the app starts:

| `--analysis` | Data saved before the start | New data | Use for |
|---|---|---|---|
| `real-time` (default) | real-time algorithm, chunk by chunk from the first chunk (progress bar for the saved part) | real time | results identical to an app that ran from the start |
| `offline-then-real-time` | offline pipeline, 2-h blocks (see *Data saved before the app started*) | real time | a faster start when hours are already saved |
| `offline` | offline pipeline, 2-h blocks, to the very end | not read; the app reports *Offline analysis finished* and stays open for reviewing | a finished experiment |

The mode is shown in the window title and written to `summary.json` (`analysis`) and to `candidates.csv` (`analysed_as` per candidate). On 4 h of BCMM1 with no new data: `offline` 26 s, `offline-then-real-time` 40 s (both 516 candidates, 385 detected), `real-time` 45 s (524 candidates, 384 detected, identical to the real-time analysis from t = 0).

Options: `--mode auto|pulsed|continuous` (laser illumination; default auto, decided from the last 5 min of Ch1), `--out_dir` (default `results/<exp_name>/`), `--cut_off` (default 0.6, from the model file), `--rel_thresh` (relative peak threshold: a Ch1 candidate must rise above this multiple of the background std; default 4.5, the value the model was trained with — lower gives more, weaker candidates for the model to score; used by the real-time and the offline analysis and saved in `summary.json`), `--y_min / --y_max` (trace range, mV; default 0–2500), `--model`, `--log_level`. Other settings are at the top of `tdifc_app.py`.

**Window.** Top: the status line (laser mode, time recorded, laser-ON time, candidates and detected peaks so far) and the raw Ch1 / Ch2 trace of the last 60 s; every candidate is highlighted with its probability (red: detected, p ≥ 0.6; grey: rejected) when the view shows 10 min or less (only the candidates in and next to the view are drawn, so panning stays fast however long the recording). The trace is full resolution (every sample) during laser-ON; with the pulsed laser, the laser-OFF gaps are drawn as 0 (their signal is not used by the analysis), which keeps about 4x less data. Missing data (a skipped chunk, a pause in a file's `time` vector) is drawn as an empty gap, not as a line across it. The time axis reads as a recording clock (h:mm:ss). Drag / scroll to move along time (last hour kept), **A** (bottom left) shows the whole hour; in a view wider than 10 min, click a laser pulse to zoom to it (the pulse ± 2 s, with its candidates highlighted). **Reset view** returns to the newest data and follows it again. **🔍 Magnifier** opens a panel beside the trace (the trace gets narrower) and a 2-s window on the trace that follows the cursor while it is over the trace, and stays where it was when the cursor leaves. Click the trace to stop its live scrolling there; the window keeps following the cursor over the stopped trace (**Reset view** returns to live). The panel shows Ch1 and Ch2 in the window at full resolution, each on its own y-axis that auto-scales to the window. With **fixed y (per pulse)** ticked (under the Magnifier button), each y-axis is instead fixed to the min / max of the laser-ON pulse under the window (without its first / last 25 ms, + 5%), so the scale does not change while the window moves inside a pulse; over a laser-OFF gap it is automatic, with the continuous laser it is set per 60-s block. Candidates in the window are marked with their probability. Showing a candidate (barcode, highlight, review panel) moves the window onto it. **⏸ Pause** stops reading new chunks (after the one in progress); the DAQ keeps saving them, the status line shows how long processing has been paused and how much data is waiting (e.g. *4.0 h of data waiting*), and the window stays usable (review, magnifier, saving). **▶ Resume** catches up on the waiting chunks (about 70x real time) and continues; nothing is skipped, the results are the same as without the pause. Pause also works while the saved data is being analysed offline at start-up: it takes effect at the next chunk read, before a block's preprocessing or between its scoring batches (within a few seconds), the status line then counts everything not analysed yet, and Resume continues the offline analysis where it stopped. Display settings (`DISPLAY_BIN`, `DISPLAY_OFF_AS_ZERO`, history length) are at the top of `tdifc_app.py`. Middle: barcode of all detected peaks since the start (time axis in whole hours), **Save barcode** as PNG. Click a barcode line or a highlight to jump there and show the candidate's 1-s window (full resolution) in three tabs: **BG subtracted** (Ch1 / Ch2 minus the 2-s rolling median, mV), **ALS residual** (the window jointly standardized, minus each channel's ALS baseline, without Ch2 scaling; made when the candidate is shown) and **ALS → Ch2 scaled** (the classifier's input: the ALS residual with Ch2 then scaled to Ch1's background std), with its time, sample, probability, laser-edge flag and file; **Save clip** saves the tab shown as PNG, ✕ closes it.

**Reviewing calls.** The panel right of the clip steps through the candidates of one set: detected peaks, near misses (0.5 ≤ p < cut-off), all rejected, all candidates, or *Reviewed* (the ones you have already judged). **⏮ First / ◀ Prev / Next ▶ / Latest ⏭** move through the set in time order (keys Home, ←, →, End); the counter shows the candidate's position in the set and how many are left to review. For the candidate on screen, **✓ Peak** (Y) or **✗ Artifact** (N) records your verdict; pressing the other button changes it, the same button again clears it. *skip reviewed* leaves out candidates already judged (not in the *Reviewed* set), *next after verdict* moves on automatically. The panel counts what has been reviewed: of the detected peaks, how many you confirmed (a live precision estimate); of the near misses and the other rejected candidates, how many you judged to be peaks (missed peaks). Verdicts go to `results/<exp_name>/review.csv` (see below). The app always uses a light theme, also when macOS is in dark mode.

**Latency tab** (next to Clearance), sub-tab **DAQ laptop → NAS**: while the app analyses a chunk file it also keeps the save time in the file's .mat header (*Created on*, DAQ laptop clock, whole seconds; from the header the file load returns) and the file's creation time on the NAS (NAS clock; from the file check the loader makes anyway), so no file is read twice and nothing extra is read at start-up. **▶ Generate report** draws, for the chunk files analysed so far, the delay per chunk over the recording, its distribution, and the time between files arriving on the NAS (dashed line: one chunk, 10 s). Delay = NAS complete − (Created on of the first chunk + data time since it) − one constant offset, with the fastest file at 0; the dashed line is the drift between the NAS clock and the DAQ's sample clock plus any lasting clock jump, fitted to the fastest file of each 10 min, and the panel **Delay after drift and jump correction** under it shows the delay without them (`delay_corrected_ms` in the CSV). The report stays as it is until **⟳ Update**. It covers the files analysed so far in any analysis mode (real time, offline then real time, offline). **💾 CSV** writes the per-chunk table to `latency_daq_nas.csv` in the results folder, **💾 PNG** the report. The plots are fixed (no zoom); the mouse wheel scrolls the page.

Sub-tab **NAS → app** (orange): how long a chunk takes from complete on the NAS to its data in the app, in three parts, each as delay per chunk over the recording and its distribution (same **▶ Generate report** / **⟳ Update** / **💾 CSV** (`latency_nas_app.csv`) / **💾 PNG**):
- **Visibility**: the NAS finished writing the chunk's last file (its modified time, NAS clock) → this computer can see it. A watcher thread checks the next 5 chunks every 20 ms with the app's own check. The NAS clock is read every 5 min from the first reply of its file server (SMB2 handshake time, ±~10 ms, read-only: no login, nothing written; a test file deleted on this NAS would land in its recycle bin). A local folder uses this computer's clock. Below 0: the file was seen while the NAS was still writing it.
- **Polling**: the watcher sees the chunk → the app finds it, for the chunks the app was waiting for (±20 ms).
- **Read**: the app starts loading the chunk → its data is in memory, all fiber files, with the median of each part: file details (stat), waiting (the 0.2-s size check of a file written less than 2 s ago, NAS clock), download, unpacking.

Visibility and polling are measured and shown only while a scan is running: real-time or offline-then-real-time mode, DiDAQ chunks (`F1/<name>_F1_<n>.mat`, up to 30 s each) that arrive while the app runs. Otherwise (offline mode, a folder without DiDAQ chunks such as 2-h files, a finished scan) the page shows only the read time and says why.

Sub-tab **App → screen** (green): from a chunk's data in memory to its result on the screen, and how long each candidate waits for the signal it needs (same **▶ Generate report** / **⟳ Update** / **💾 CSV** (`latency_app_screen.csv` per chunk, `latency_app_screen_candidates.csv` per candidate) / **💾 PNG**; `tdifc/app_latency.py`). All times are this computer's clock, so no clock offset is involved:
- **Waiting for signal** (per candidate, recording time from sample numbers): the peak → the end of the chunk with which it is reported (pulsed laser: the laser-ON segment ended; continuous: the 60-s buffer was full; first minute: the start-up).
- **Processing**: data in memory → background removal, threshold, candidates and windows done (`streaming.analyse`).
- **Scoring**: the model on the candidates, the trace points and the rows of `candidates.csv`.
- **Holding**: → handed to the window; a chunk is held while the analysis waits for more signal (the first minute; continuous laser: until its 60-s buffer is full).
- **Display**: handed to the window → the window has applied it, redrawn the plots and is free again, split into the wait for the window's next look (every 100 ms, `GUI_REFRESH_MS`; it was 500 ms) and applying + redrawing. The display then shows the plots at its next refresh (≤ 1 frame), not measured.

The top line adds them up per candidate: waiting for signal + read → shown of the chunk that reports it. Only real-time chunks that arrived while the app was waiting for them are counted (saved chunks are analysed back to back and queue up); a file fed in 10-s slices is not timed. Measured on 4 min of simulated scans at real-time speed (2026-12-01): pulsed — waiting median 13 s (the first minute's candidates up to 49 s), processing 25 ms, scoring 2 ms, display 0.25 s with the window looking every 500 ms (0.23 s of it waiting for its next look), 79 ms with 100 ms (69 ms waiting, 11 ms redrawing); continuous — waiting median 24 s (max 60 s), holding median 22 s, processing 18 ms (165 ms for the 62-s buffer), scoring up to 1.8 s for a buffer with ~50 candidates, display 0.5 s with 500 ms, 116 ms with 100 ms (redrawing a 60-s buffer: ~30-50 ms).

Sub-tab **End to end** (violet): the latency of every candidate, from its peak to it being shown, as **A + B + C** (same **▶ Generate report** / **⟳ Update** / **💾 CSV** (`latency_end_to_end.csv` per candidate, `latency_end_to_end_chunks.csv` the B correction per chunk) / **💾 PNG**; `tdifc/e2e_latency.py`). Per candidate, because each candidate has its own A; B and C belong to the chunk that reports it (the same for all its candidates). Shown for detected cells (probability ≥ the cut-off) and for all candidates, with the median of each part:
- **A**, waiting for signal: its peak → the end of the chunk that reports it (recording time; App → screen page).
- **B**, DAQ → NAS of that chunk: the delay of the DAQ laptop → NAS page, i.e. the time the chunk is complete on the NAS (the last write of its last fiber file, so the copy by the sync tool is included; ScBgMM60 D68 R2: the copy takes median 100 ms, max 0.49 s) − the end of its data, corrected for the drift and lasting jumps fitted on that page (the fastest chunk of each 10 min fitted with a straight line plus a level shift at each jump > 0.1 s that holds for 20 min; a slowdown that comes back stays). On BCMM1 (20 h): drift −2.33 ppm and one jump of −0.75 s at 10.87 h (chunk 3912) found automatically; corrected median 2 ms, max 0.22 s (before: median 0.84 s, max 1.12 s). Under 30 min of chunks no fit.
- **C**, NAS → screen of that chunk: shown − its NAS modified time on this computer's clock (the NAS clock read from its file server), as C1 = NAS → data in memory and C2 = in the app.

Two groups: **Live** (the chunk arrived while the app was waiting for it), total = A + B + C; **Saved data** (the chunk was saved before the app read it, e.g. the app started after the recording), total = A + B + read + processing + scoring + holding + display: visibility and polling cannot be measured, as they need the app to be waiting while the file arrives. Under the summary, **Mean of each part**: horizontal bars, log scale, with the 95 % confidence interval of the mean (1.96 × SD / √n), and **Share of the mean total**: two pie charts, with and without the wait for signal; means because, unlike medians, they add up to the mean total; for the detected cells (all candidates if none) of the live group, or the saved data if nothing is live yet. Colours: the shades of each part's own page (App → screen green, DAQ laptop → NAS blue, NAS → app orange). Not included: the save + sync time of the fastest chunk, a constant ≥ 0 that cannot be measured without the DAQ laptop's clock, so the totals are lower bounds.

**Folder watch (v5).** The Mac answers "no such file" from its cache for ~30 s, so with plain polling new chunks were seen 2–30 s after the NAS wrote them (in bursts of 3; measured on a live scan, 2026-11-18). A folder listing sees them in 0.2–0.4 s but costs ~0.27 ms per file (2 s at 7,200 files, a 20-h scan). In the live modes the watcher therefore keeps a folder watch (kqueue → SMB change notify) on F1, F2 …, and wakes the worker as soon as the next chunk is complete (the 1-s check stays as a fallback). On the live ScBgMM55 scan: visibility median 15 ms (max 129 ms), polling median 22 ms (was 0.44 s); a new chunk's read now includes the 0.2-s size check (median 0.32 s), because the file can be seen while it is still being written. The file-age check uses the NAS clock (with the NAS ~24 min slow, every file looked old to the Mac's clock). Measured cost of the measurement: none on the chunk processing or the NAS reads (within noise); the clock reading takes ~0.2 s of network time every 5 min in its own thread.

**Clearance tab**: **▶ Generate plot** makes the clearance plot and its exponential fit; before the click nothing is computed. From then on the plot follows the new data.

**Output** (`results/<exp_name>/`; `candidates.csv` and `summary.json` are rewritten from the start each time the app is started, `review.csv` is kept):
- `candidates.csv`: one row per candidate as soon as it is scored: `sample`, `time_s`, `time_h`, `chunk`, `source_file`, `laser_mode`, `at_laser_edge` (≤ 25 ms from a laser ON/OFF edge), `p_fusion_lr1e-4_wd_ls_torch` (5-seed mean), `detected` (p ≥ cut-off), `analysed_as` (`offline`: saved before the app started; `real-time`).
- `review.csv`: one row per verdict, appended, never wiped: `sample`, `time_s`, `time_h`, `source_file`, the model probability, `model_call` (peak / artifact at the cut-off), `operator_label` (peak / artifact; empty = verdict cleared), `reviewed_at`. The last row of a sample is its verdict. After a restart the verdicts are matched back to the candidates by sample number (the analysis is deterministic, so the same candidates come back).
- `summary.json`: hours recorded, laser-ON hours, candidates, detected peaks (all and not at a laser edge), detected peaks per laser-ON hour, and `saved_data_analysed_offline` (chunks, 2-h blocks, the time from which real time took over, seconds taken); updated with every chunk.

**Testing without the DAQ.** Replay a recorded scan into a folder and point the app at it (two terminals):

```
python simulate_acquisition.py --mat "<recording>.mat" --save_dir sim --exp_name TEST --speed 10
python tdifc_app.py --save_dir sim --exp_name TEST
```

`--speed 10` writes a 10 s chunk every second (`0` = all at once); `--layout single` puts both channels in F1; `--start_min`, `--minutes` select part of the recording; several `--mat` files are replayed one after the other; `--first_chunk` continues the numbering of an earlier run (e.g. first write 3 h at `--speed 0` as already-saved data, start the app, then add live chunks).

**Latency (DAQ → window).** `python tdifc_app.py ... --latency` times every chunk on its way from the DAQ to the window, without any change to DiDAQ: the save time MATLAB writes into each `.mat` header (DAQ laptop clock), the file's creation time on the NAS (NAS clock), and this computer's clock when the app finds, loads, preprocesses, scores and draws the chunk. Every 10 min the app also reads the NAS clock by creating and deleting a small file next to the experiment folder (`--clock_probe_dir` to put it elsewhere). Results: `latency_chunks.csv`, `latency_candidates.csv`, `latency_clock.csv` in the results folder. Summarize with

```
python latency_report.py results/<exp_name> --laptop_clock_file /Volumes/Public/laptop_clock.txt
```

The DAQ laptop's clock cannot be read from here (in July 2025 it was ~13 min off the NAS). Run this on the laptop just before or after the recording, writing straight to the NAS (not into the synced folder):

```
(Get-Date).ToString("o") | Set-Content -Encoding ascii "\\129.10.224.25\Public\laptop_clock.txt"
```

or give the difference as `--laptop_minus_nas <s>`. Without either, the laptop → NAS sync time and the totals are lower bounds (the fastest sync is taken as 0 s). The report splits the time into: A waiting for the 10-s chunk to fill, B saving on the laptop, C sync to the NAS, D the app finding the file (1-s polling), E loading, F preprocessing, G scoring, H drawing, and W the detector waiting for a later chunk (end of the laser-ON segment). Times involving the DAQ laptop are ±0.5 s (the header has whole seconds). `python latency_report.py --history "<experiment folder>" --every 10` gives B and the NAS − laptop difference for a past recording from its files alone. Only `tdifc_app.py` has `--latency` (not the desktop app).

## Desktop app (macOS)

`tdifc_app_desktop.py` is `tdifc_app.py` with a start-up window, packaged as **t-DiFC Live v10.app**, so the app can be shared with people who do not use the terminal (no Python or environment needed).

**Build** (on a Mac, in this folder, with the environment of *Setup*):

```
./build_mac.sh
```

It takes about 3 min and writes `dist/t-DiFC Live v10.app` (~500 MB, PyTorch included) and **`dist/t-DiFC-Live-v10-mac-arm64.zip`** (~180 MB), the file to share (e.g. as a GitHub Release asset or by Teams / OneDrive). A build on Apple silicon runs on Apple-silicon Macs (M1 or later, macOS 12+); build on an Intel Mac for Intel Macs. `build/` and `dist/` are not committed.

**Use.** Unzip, move *t-DiFC Live v10* to Applications and double-click it. The start-up window asks for:
- **Data**: the experiment folder DiDAQ writes into (the one with `F1`, `F2`, …; choosing `F1` itself also works). The experiment name is read from the chunk files, and the window shows what it found (e.g. *7490 chunk files, about 20.8 h*). A folder that is still empty is fine: the app waits for DiDAQ.
- **Analysis**: real time (default), offline then real time, or offline only (as `--analysis`).
- **Results**: by default `~/Documents/t-DiFC results/<experiment name>/`, with `candidates.csv`, `summary.json`, `review.csv` and the log `tdifc_app.log`.
- **Advanced options**: laser illumination, fiber folders, probability cut-off, relative threshold (× background std, default 4.5), signal y-range.

**Start** opens the main window (as `tdifc_app.py`). The choices are remembered for the next start. From the terminal, the desktop version still takes the options of `tdifc_app.py`; with `--save_dir` and `--exp_name` it skips the start-up window.

**Another scan without closing the app.** **📂 New scan…** (top right, next to Pause) opens the start-up window again; the current analysis goes on while you choose, and Cancel changes nothing. After **Start** and a confirmation, the current analysis stops and the app starts again on the new scan (a fresh start, so nothing of the previous scan is carried over). Its results stay in their folder; if the new scan uses the same results folder, its `candidates.csv`, `summary.json` and `tdifc_app.log` are replaced (`review.csv` is kept), and the confirmation says so. (`tdifc_app.py` from the terminal has no start-up window: there the scan is chosen on the command line.)

**First start on another Mac.** The app is not signed with an Apple Developer ID, so macOS blocks it the first time: *"t-DiFC Live v10" cannot be opened* (or *Apple could not verify…*). Once per Mac:
- macOS 14 and older: right-click (Control-click) the app → **Open** → **Open**.
- macOS 15 and newer: double-click once, then **System Settings → Privacy & Security**, scroll down to *"t-DiFC Live v10" was blocked* → **Open Anyway**.

macOS then asks once for access to the network volume (NAS) and the Documents folder: allow both. (Signing and notarizing the app with an Apple Developer account removes the warning.)

## How the real-time preprocessing relates to the pipeline

The app runs the pipeline's own functions (`peak_detection.py`, `scan_preprocessing.py`, `spectral.py`, copied) on the data stream (`tdifc/streaming.py`):

- **Pulsed laser** (~10 s ON / ~40 s OFF): laser-ON segments by Otsu thresholding of Ch1, the same 5-sample ON/OFF overshoots, segments shorter than the 2 s background window treated as OFF, and each segment's 2 s rolling-median background removal and adaptive 4.5σ peak detection (candidates < 100 ms apart merged). Every chunk is analysed as it arrives. A segment is processed once it is complete (laser OFF again), i.e. whole, as offline: a segment still ON at the end of a chunk waits for the next chunk. Its candidates therefore appear with the chunk in which the laser switched OFF: 0–20 s after the peak (about 10 s on average). The only difference from offline: the Otsu threshold is computed from the last 5 min of Ch1 (it follows slow drifts of the laser level) instead of once per recording file.
- **Continuous laser**: the signal is analysed in 60-s buffers (6 chunks; `CONT_BUFFER_S` in `tdifc/streaming.py`). Each buffer is preprocessed as one segment together with the last 2 s of the previous buffer: its last 1 s (`CONT_TAIL_S`), whose candidates were left for this buffer, and 1 s before that (`CONT_CONTEXT_S`) for the 2-s background median. The start of that segment is moved back to the nearest even second of the recording (`CONT_ALIGN_GRID`), as offline: the adaptive threshold is set per 2-s block counted from the segment's start, and a 1-s shift of the blocks changes ~17% of the candidates (mostly noise near the threshold). The stitched signal was already received, so it adds no delay. On 50 h of continuous scans (`compare_continuous_context.py`, `results/continuous_context/FINDINGS.md`): 0.5% of candidates differ from offline, 2 of 2,636 detected cells. Candidates in the last 1 s of the buffer are left for the next buffer, so none is lost or counted twice. The trace and the candidates are shown once per buffer (delay 1–61 s after the peak).
- **Windows and scoring** as offline: 2,001-sample window of the background-subtracted signal (OFF gaps = 0) around each candidate, invalid mask, joint standardization; spectral input (ALS + Ch2 scaling, centre ±100 ms, 0–300 Hz); 5-seed mean probability; detected if ≥ 0.6.
- Processing starts after the first minute of data (needed for the Otsu threshold and the pulsed / continuous decision); the first minute is shown when it is analysed.
- **Data saved before the app started** (app started during an experiment, or restarted): these chunks are analysed as by the offline pipeline, in 2-h blocks (its recording-file length), each with its own pulsed / continuous decision and Otsu threshold (`preprocess_pulsed` / `preprocess_regular`, `build_windows`), and scored in one batch; the display is updated once per block. The status line says which part of the recording is being analysed and the step (e.g. *0:00 - 2:00 h (block 1 of 2) - scoring the candidates*), with a progress bar under it for the current block that starts again for the next block. Unlike the offline files, a block ends in a laser-OFF gap of at least 2 s, so no pulse is cut in two. The real-time analysis then continues from the last laser-OFF gap before the end of the saved data, with the last minutes as context, so no candidate is counted twice or missed. On 4 h of BCMM1 (3.83 h saved, the rest arriving live): 34 s for the saved part; compared with the offline pipeline on the two 2-h files, 516 of 518 candidates in common (the others at the file boundary), the same 385 detected peaks and identical probabilities.

`check_streaming.py "<file>.mat" --score` replays a recording through the real-time path and compares it with the offline per-file preprocessing. On two 2-h pulsed clearance-cohort files (`logs/check_streaming.log`):

| File | Candidates offline / real time / common | Same model window (common) | Same call (common) | Detected offline / real time |
|---|---|---|---|---|
| BCMM1 `_Pulsed_19` | 150 / 160 / 147 | 97% identical | 100% | 72 / 71 |
| BCL12-3-1 `_Pulsed_25` | 61 / 59 / 59 | 97% identical | 100% | 2 / 2 |

The candidates found by only one of the two lie within ~0.5 s of a laser edge: a threshold a few mV different moves a segment's start by a few samples, which changes the peak detection of near-threshold candidates (offline too: it depends on the threshold of the whole file).

## The PyTorch model

`train_fusion_torch.py` is the PyTorch port of the pipeline's `05_train.py`, on the same splits (copied to `data/`):

- **Architecture** (`tdifc/model.py`, same layers as `fusion_model.py`): time branch, 5 × [Conv1d 16/32/64/64/64, k 9/9/7/5/5, BatchNorm, ReLU, MaxPool 2] + global average and max pooling (128-d) on the jointly standardized 2 × 2001 window; spectral branch, 3 × [Conv1d 16/32/32, k 5/5/3, BatchNorm, ReLU (MaxPool 2 ×2)] + Flatten + Dropout 0.3 + Dense 64 on the 61 × 3 centre spectrum; head Dropout 0.3, Dense 32, Dropout 0.3, Dense 1 (sigmoid). Keras defaults kept: Glorot-uniform kernels, zero biases, BatchNorm ε 1e-3, momentum 0.99.
- **Training**: Adam 1e-4, decoupled weight decay 1e-4 on the kernels after every step, label smoothing 0.05, batch 64, ≤ 60 epochs, ReduceLROnPlateau (×0.5, patience 4, min 1e-6) and early stopping (patience 8, best weights restored) on the plain validation BCE, seeds 0–4; spectral input standardized with the training-set statistics. About 3 min on Apple silicon (`--device auto` uses the GPU, MPS; `--device cpu` ~5× slower).
- **Model file** `models/fusion_lr1e-4_wd_ls_torch.pt`: the 5 seeds' weights, the spectral standardizer (so the app needs no training data) and the cut-off; loaded with `torch.load(..., weights_only=True)`.

Test and validation results at the 0.6 cut-off (`python evaluate_fusion_torch.py`; 95% scan-level bootstrap CIs; `models/metrics_at_0.6.csv`, `models/torch_vs_keras.csv`):

| | PyTorch, test | Keras (original), test | PyTorch, val | Keras, val |
|---|---|---|---|---|
| AUC | 0.978 [0.878, 0.990] | 0.980 [0.882, 0.991] | 0.993 [0.969, 0.998] | 0.991 [0.960, 0.997] |
| Sensitivity | 0.848 [0.310, 0.923] | 0.843 [0.297, 0.920] | 0.915 [0.704, 0.950] | 0.872 [0.676, 0.908] |
| Specificity | 0.977 [0.947, 0.997] | 0.986 [0.964, 1.000] | 0.987 [0.968, 1.000] | 0.987 [0.970, 1.000] |
| TP / FP / TN / FN | 367 / 10 / 423 / 66 | 365 / 6 / 427 / 68 | 214 / 3 / 231 / 20 | 204 / 3 / 231 / 30 |

On the same windows the two ensembles agree closely (test: Pearson r 0.996 between probabilities, same call at 0.6 for 99.3% of windows; val: r 0.994, 97.4%). The PyTorch model calls slightly more peaks (test: 2 more true and 4 more false positives); all differences are within the CIs. Retraining is not bit-identical across machines (GPU), so a retrained model gives slightly different numbers.

Retrain / re-evaluate:

```
python train_fusion_torch.py        # overwrites models/fusion_lr1e-4_wd_ls_torch.pt
python evaluate_fusion_torch.py
```
