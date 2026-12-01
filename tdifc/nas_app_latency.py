"""
NAS -> app latency (the app's Latency tab, page "NAS -> app"): for every chunk, from "complete on the
NAS" to "its data is in the app", in three parts. A chunk is complete when the last of its fiber files
is; every time below is that of the chunk (its last file).

  visibility  NAS modified -> this computer can see the chunk.
              NAS modified: the time the NAS gives the file when it has written it (NAS clock; its
              creation time is ~30-90 ms earlier, when the sync tool started the copy).
              Can see: a watcher thread checks the next Watcher.AHEAD chunks every WATCH_EVERY_S, with
              the same check as the app (os.path.exists of every fiber file), and notes when each first
              says yes (this computer's clock). The two clocks are tied every CLOCK_EVERY_S by the NAS
              clock that the file server sends in its first reply (SMB2 NEGOTIATE SystemTime, read-only:
              no login, nothing written). A local folder has this computer's clock (offset 0).
              The watcher also keeps a folder watch (kqueue) on F1, F2 ...: without it the Mac answers
              "no such file" from its cache for ~30 s, so new files were seen 2-30 s late (measured on
              a live scan, 2026-11-18); with it they are seen ~0 s after the NAS writes them.
  polling     the watcher sees the chunk -> the app's worker finds it. The watcher wakes the worker
              when the chunk it waits for is complete (it also checks every POLL_SECS itself).
              Only chunks the worker was waiting for (not found at its previous check, no pause since).
              This computer's clock only.
  read        the worker starts loading the chunk -> its data is in memory (this computer's clock),
              with the parts summed over its fiber files: file details (os.stat), waiting (a file not
              complete yet: retries), download (the file's bytes) and unpacking (loadmat).

Visibility and polling are only for a scan in progress: real-time or offline-then-real-time mode
(the app starts the watcher only then), the DiDAQ layout (F1/<name>_F1_<n>.mat: the next file's name is
known), chunks of at most LIVE_CHUNK_MAX_S, and only chunks the watcher saw missing first (not those
already saved when it reached them).
"""
import csv
import os
import re
import select
import socket
import struct
import subprocess
import threading
import time

import numpy as np

WATCH_EVERY_S = 0.02     # watcher: check of the next chunk's files
CLOCK_EVERY_S = 300      # NAS clock read every 5 min (it drifts ~16 ppm: ~5 ms in 5 min)
CLOCK_TRIES = 5          # handshakes per reading; the one with the shortest round trip is kept
_EPOCH_1601 = 11644473600


class NasAppLog:
    """Thread-safe store of the times; filled by the worker, the watcher and the clock threads, read by
    the GUI (snapshot) when a report is made."""

    def __init__(self):
        self._lock = threading.Lock()
        self.files = {}     # file name -> dict(stat, wait, download, unpack (s), bytes, mtime, birth)
        self.reads = {}     # chunk -> (start, end of its load (this computer), file names)
        self.seen = {}      # chunk -> (time the worker found it ready, it was waiting for it)
        self.visible = {}   # chunk -> time the watcher first saw it complete (only if seen missing first)
        self.clock = []     # (this computer's time, NAS - this computer (s), uncertainty (s))
        self.notes = {}     # "watcher" / "clock" -> state text for the report

    def file_read(self, name, **kw):
        with self._lock:
            self.files[name] = kw

    def chunk_read(self, idx, t0, t1, names):
        with self._lock:
            self.reads[idx] = (t0, t1, tuple(names))

    def found(self, idx, t, waited):
        with self._lock:
            self.seen.setdefault(idx, (t, bool(waited)))

    def saw(self, idx, t):
        with self._lock:
            self.visible.setdefault(idx, t)

    def clock_reading(self, t, offset, unc):
        with self._lock:
            self.clock.append((t, offset, unc))

    def note(self, key, text):
        with self._lock:
            self.notes[key] = text

    def snapshot(self):
        with self._lock:
            return dict(files=dict(self.files), reads=dict(self.reads), seen=dict(self.seen),
                        visible=dict(self.visible), clock=list(self.clock), notes=dict(self.notes))


LOG = NasAppLog()
LIVE_CHUNK_MAX_S = 30    # visibility / polling only for DiDAQ-size chunks (10 s; a late save can make ~18 s)


def nas_offset():
    """Latest NAS - this computer's clock (s), None if not read (yet)."""
    with LOG._lock:
        return LOG.clock[-1][1] if LOG.clock else None


# ------------------------------------------------------------------ watcher ---
def _open_watch(dirs):
    """A kqueue watching these folders (macOS / BSD), or None. While it is open, macOS asks the file
    server to report changes in them (SMB change notify), so a new file is seen at once instead of
    after the ~30 s for which the Mac otherwise keeps answering "no such file" from its cache."""
    if not dirs or not hasattr(select, "kqueue"):
        return None, []
    kq, fds = select.kqueue(), []
    for d in dirs:
        try:
            fd = os.open(d, getattr(os, "O_EVTONLY", 0x8000))
        except OSError:
            continue
        fds.append(fd)
        kq.control([select.kevent(fd, filter=select.KQ_FILTER_VNODE,
                                  flags=select.KQ_EV_ADD | select.KQ_EV_CLEAR,
                                  fflags=select.KQ_NOTE_WRITE | select.KQ_NOTE_EXTEND | select.KQ_NOTE_ATTRIB)], 0)
    return kq, fds


def _close_watch(kq, fds):
    for fd in fds:
        try:
            os.close(fd)
        except OSError:
            pass
    if kq is not None:
        kq.close()


class Watcher(threading.Thread):
    """Notes when this computer can first see each new chunk, keeps a folder watch on the chunk folders
    and wakes the worker as soon as the chunk it waits for is complete.
    next_idx(): the chunk the worker reads next (None: not known yet); ready(i): True / False, None while
    the layout is not known or is not DiDAQ's (nothing to watch); dirs(): the folders of the chunk files
    (F1, F2 ...); wake(): wakes the worker. Chunks i .. i + AHEAD - 1 are checked every `every` s, so every
    chunk of a burst is timed."""
    AHEAD = 5

    def __init__(self, next_idx, ready, stop_event, dirs=None, wake=None, log=LOG, every=WATCH_EVERY_S):
        super().__init__(daemon=True, name="nas-watcher")
        self.next_idx, self.ready, self.stop, self.log, self.every = next_idx, ready, stop_event, log, every
        self.dirs, self.wake = dirs, wake

    def run(self):
        i, missing, done = None, set(), set()
        kq, fds, watched = None, [], ()
        self.log.note("watcher", "waiting for the first chunk")
        try:
            while not self.stop.is_set():
                n = self.next_idx()
                if n is not None and (i is None or i < n):    # start, or the worker skipped a chunk
                    i = n
                    missing = {k for k in missing if k >= i}
                    done = {k for k in done if k >= i}
                if i is None or self.ready(i) is None:
                    self.stop.wait(0.5)
                    continue
                ds = tuple(self.dirs() or ()) if self.dirs else ()
                if ds != watched:                             # first time, or a fiber folder more
                    _close_watch(kq, fds)
                    kq, fds = _open_watch(ds)
                    watched = ds
                    self.log.note("watcher", f"watching {len(fds)} folder(s), checks every {self.every * 1e3:.0f} ms")
                moved = False
                for k in range(i, i + self.AHEAD):
                    if k in done:
                        continue
                    r = self.ready(k)
                    t = time.time()
                    if r:
                        done.add(k)
                        if k in missing:                      # it appeared while being watched
                            self.log.saw(k, t)
                            if self.wake is not None and k == i:
                                self.wake()
                    else:
                        missing.add(k)
                    if k == i and r:
                        moved = True
                while i in done:                              # the next chunk to wait for
                    done.discard(i)
                    missing.discard(i)
                    i += 1
                if moved and not missing:
                    continue                                  # chunks saved before: on at once
                if kq is not None:
                    kq.control(None, 16, self.every)          # a folder event or the next check
                else:
                    self.stop.wait(self.every)
        finally:
            _close_watch(kq, fds)


# -------------------------------------------------------------------- clock ---
def file_server(path):
    """(host, file system type) of the network share that holds path (macOS / Linux mount table), or
    None for a local disk."""
    p = os.path.abspath(path)
    while not os.path.exists(p) and os.path.dirname(p) != p:   # the folder may not exist yet
        p = os.path.dirname(p)
    p = os.path.realpath(p)
    try:
        out = subprocess.run(["mount"], capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return None
    best = None
    for line in out.splitlines():
        m = re.match(r"^(\S+) on (.+?) (?:\((\w+)|type (\w+))", line)
        if not m:
            continue
        src, mnt, fs = m.group(1), m.group(2), m.group(3) or m.group(4)
        if (p == mnt or p.startswith(mnt.rstrip("/") + "/")) and (best is None or len(mnt) > len(best[0])):
            best = (mnt, src, fs)
    if best is None or best[2] not in ("smbfs", "cifs", "smb3", "afpfs", "nfs", "nfs4"):
        return None
    src = best[1]
    host = re.match(r"^//(?:[^@/]*@)?([^/]+)", src) if src.startswith("//") else re.match(r"^([^:]+):", src)
    return (host.group(1).split(":")[0], best[2]) if host else None


def smb_clock(host, tries=CLOCK_TRIES, timeout=3.0):
    """(NAS - this computer (s), uncertainty (s)) from the SystemTime of the file server's SMB2
    NEGOTIATE reply (its clock, 100 ns), the reply with the shortest round trip of `tries`; the
    uncertainty is half that round trip. Read-only: only the first message of a connection."""
    hdr = b"\xfeSMB" + struct.pack("<HHIHHIIQIIQ16s", 64, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, b"\0" * 16)
    dialects = (0x0202, 0x0210, 0x0300, 0x0302)
    neg = struct.pack("<HHHHI16sIHH", 36, len(dialects), 1, 0, 0, b"t-DiFC clock\0\0\0\0", 0, 0, 0)
    msg = hdr + neg + b"".join(struct.pack("<H", d) for d in dialects)
    best = None
    for _ in range(tries):
        with socket.create_connection((host, 445), timeout=timeout) as s:
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            t0 = time.time()
            s.sendall(struct.pack(">I", len(msg)) + msg)
            buf = b""
            while len(buf) < 4:
                b = s.recv(4 - len(buf))
                if not b:
                    raise OSError("connection closed")
                buf += b
            n = struct.unpack(">I", buf)[0] & 0xFFFFFF
            buf = b""
            while len(buf) < n:
                b = s.recv(n - len(buf))
                if not b:
                    raise OSError("connection closed")
                buf += b
            t1 = time.time()
        if buf[:4] != b"\xfeSMB" or len(buf) < 112:
            raise OSError("not an SMB2 reply")
        ft = struct.unpack_from("<Q", buf, 64 + 40)[0]
        if ft == 0:
            raise OSError("the file server sends no time")
        r = (ft / 1e7 - _EPOCH_1601 - (t0 + t1) / 2, (t1 - t0) / 2)
        best = r if best is None or r[1] < best[1] else best
    return best


class NasClock(threading.Thread):
    """NAS clock - this computer's clock, every CLOCK_EVERY_S, for the folder's file server."""

    def __init__(self, folder, stop_event, log=LOG, every=CLOCK_EVERY_S):
        super().__init__(daemon=True, name="nas-clock")
        self.folder, self.stop, self.log, self.every = folder, stop_event, log, every

    def run(self):
        srv = file_server(self.folder)
        if srv is None:
            self.log.clock_reading(time.time(), 0.0, 0.0)
            self.log.note("clock", "local folder: file times on this computer's clock")
            return
        host, fs = srv
        if fs not in ("smbfs", "cifs", "smb3"):
            self.log.note("clock", f"{host} ({fs}): its clock cannot be read (only an SMB share)")
            return
        while True:
            try:
                off, unc = smb_clock(host)
                self.log.clock_reading(time.time(), off, unc)
                self.log.note("clock", f"NAS clock {off:+.3f} s ± {unc * 1e3:.0f} ms vs this computer "
                                       f"(SMB, {host}, {time.strftime('%H:%M')})")
            except Exception as e:
                self.log.note("clock", f"NAS clock of {host} could not be read ({e}); tried again in "
                                       f"{self.every / 60:.0f} min")
            if self.stop.wait(self.every):
                return


# ----------------------------------------------------------------- analysis ---
def _stats(v):
    v = np.asarray(v, float)
    return dict(n=len(v), median=float(np.median(v)), p95=float(np.percentile(v, 95)), max=float(v.max())) \
        if len(v) else dict(n=0)


def analyse(snap, chunks):
    """snap: LOG.snapshot(); chunks: {idx: (file name, data start s, data end s)} (the chunks analysed).
    Returns {'visibility' | 'polling' | 'read': dict(idx, hours, ms, stats, ...)}, 'rows' (per chunk,
    for the CSV), 'notes', or None if no chunk was read yet."""
    files, reads, seen, visible = snap["files"], snap["reads"], snap["seen"], snap["visible"]
    idx = sorted(k for k in chunks if k in reads)
    if not idx:
        return None
    clock = sorted(snap["clock"])
    ct = np.array([c[0] for c in clock], float)
    co = np.array([c[1] for c in clock], float)
    out = dict(notes=snap["notes"], n_chunks=len(idx), last=idx[-1], clock=clock)
    rows, parts = [], {k: [] for k in ("stat", "wait", "download", "unpack", "other")}
    sec = {k: dict(idx=[], hours=[], ms=[]) for k in ("visibility", "polling", "read")}
    not_waited = not_watched = 0
    for k in idx:
        t0, t1, names = reads[k]
        f = [files[n] for n in names if n in files]
        row = dict(chunk=k, data_end_s=chunks[k][2], read_start=t0, read_end=t1, read_ms=(t1 - t0) * 1e3,
                   bytes=sum(x["bytes"] for x in f))
        for p in ("stat", "wait", "download", "unpack"):
            row[f"{p}_ms"] = sum(x[p] for x in f) * 1e3
        row["other_ms"] = max(0.0, row["read_ms"] - sum(row[f"{p}_ms"] for p in ("stat", "wait", "download", "unpack")))
        h = chunks[k][2] / 3600
        sec["read"]["idx"].append(k), sec["read"]["hours"].append(h), sec["read"]["ms"].append(row["read_ms"])
        for p in parts:
            parts[p].append(row[f"{p}_ms"])
        tv = visible.get(k) if chunks[k][2] - chunks[k][1] <= LIVE_CHUNK_MAX_S else None
        if tv is None:
            not_watched += 1
        else:
            row["visible"] = tv
            s = seen.get(k)
            if s is not None:
                row["found"], row["waited"] = s[0], int(s[1])
                if s[1]:
                    row["polling_ms"] = (s[0] - tv) * 1e3
                    sec["polling"]["idx"].append(k), sec["polling"]["hours"].append(h)
                    sec["polling"]["ms"].append(row["polling_ms"])
                else:
                    not_waited += 1
            if f and len(ct):
                mt = max(x["mtime"] for x in f)
                off = float(np.interp(tv, ct, co))
                row.update(nas_modified=mt, nas_minus_mac_s=off, visibility_ms=(tv - (mt - off)) * 1e3)
                sec["visibility"]["idx"].append(k), sec["visibility"]["hours"].append(h)
                sec["visibility"]["ms"].append(row["visibility_ms"])
        rows.append(row)
    for k, s in sec.items():
        s["hours"], s["ms"] = np.array(s["hours"], float), np.array(s["ms"], float)
        s["stats"] = _stats(s["ms"])
        out[k] = s
    out["read"]["parts"] = {p: float(np.median(v)) for p, v in parts.items()}
    out["read"]["bytes"] = float(np.median([r["bytes"] for r in rows]))
    out.update(rows=rows, not_watched=not_watched, not_waited=not_waited)
    return out


CSV_COLS = ["chunk", "data_end_s", "nas_modified_nas_clock", "nas_minus_mac_s", "visible", "found", "waited",
            "read_start", "read_end", "visibility_ms", "polling_ms", "read_ms", "stat_ms", "wait_ms",
            "download_ms", "unpack_ms", "other_ms", "bytes"]


def write_csv(path, a):
    """Per-chunk table of an analyse() result (times: epoch s, this computer's clock unless named)."""
    key = {"nas_modified_nas_clock": "nas_modified"}
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_COLS)
        for r in a["rows"]:
            vals = []
            for c in CSV_COLS:
                v = r.get(key.get(c, c))
                if v is None:
                    vals.append("")
                elif isinstance(v, float):
                    vals.append(f"{v:.6f}" if c in ("nas_modified_nas_clock", "visible", "found", "read_start",
                                                    "read_end", "nas_minus_mac_s") else f"{v:.3f}")
                else:
                    vals.append(v)
            w.writerow(vals)
