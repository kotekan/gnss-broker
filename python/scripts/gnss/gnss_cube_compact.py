#!/usr/bin/env python3
"""Offline compaction of the raw beam-cube archive into L0 HDF5 files and summed rungs.

    gnss_cube_compact.py compact  --raw DIR --out ROOT [--include-open] [--batch N]
        raw rawFileWrite bundles  ->  L0 HDF5, one file per (pointing, sender, UTC day):
        <ROOT>/l0/<pointing>/<sender>/<YYYYMMDD>.h5. A sender whose geometry (bins, elements)
        changes inside a day, at a config regeneration, continues in <YYYYMMDD>_<B>b<E>e.h5
        beside it: the plain file keeps the day's first geometry, and rungs are cut from the
        plain files only. Only live slots are kept (a slot with
        n_rec == 0 is silence, not a zero -- see gnssRecord.hpp), the pad is dropped, and the
        window's UTC is written next to its F-engine sample index. Idempotent: a manifest at
        <ROOT>/l0/manifest.jsonl records every raw file already folded in or refused (see
        load_manifest).
    gnss_cube_compact.py rung     --n 12|60 FILE.h5 [...] --out ROOT
        L0  ->  <ROOT>/rung<n>/...: sums over n consecutive windows (absolute blocks,
        idx // n, so every sender's rungs line up in time), accumulated in float64 and stored
        as float32. One row per (block, slot, prn).
    gnss_cube_compact.py ls       FILE.h5 [...]
        completeness: windows present vs each file's own span, holes attributed sender-drop /
        host-wide / downstream, live rows, bytes.
    gnss_cube_compact.py verify   --raw FILE.raw --l0 ROOT [--n 50]
        round trip: N random live (window, slot) cells of a raw file re-read from the L0 tree
        and compared bit for bit (float32 in, float32 out; nothing here is a summary).

Run on cf06 with /home/kvand/gnss/venv/bin/python (venv-ft has no h5py) and absolute paths,
never on a node: the raw tree is on /mnt/cs00, and the nodes are production trackers.

The time axis. A frame carries utc0 (UTC of F-engine sample 0); the one utc0 every frame of a
raw file carries dates them all, gated against the file's mtime: rawFileWrite closes a file
within seconds of its last frame, so |utc(last window) - mtime| > --mtime-tol seconds means the
epoch does not describe the file (or the F-engine restarted since), and the file is refused
rather than misdated. A file whose frames carry no utc0 (v2), or more than one (an F-engine
re-base inside the file), is refused. A refusal is recorded in the manifest; the file is read
again only if its size or mtime changes or --redo is given. A folded file whose size changed is
skipped unless --redo is given (see cmd_compact).

Nothing here is a dB, and nothing is a mean. L0 copies the frame's linear sums with their term
counts (`w`), so cells still add; a rung is a sum of sums. The one derived quantity, the rung's
`cohref` = SUM_windows coh[e] * conj(coh[ref_elem]), exists because a coherent sum across
windows needs a common phase reference (phi0 is per window), while the cross-element product
is blind to that common phase and is the per-element relative response the phased-array
calibration wants. `ref_elem` is recorded in the attrs; `cohpow` = SUM_windows |coh|^2.
The reference must carry the signal in every window it multiplies: rung_reference() chooses it
by how well the windows of a block add against it, never by its power.

@author Keith Vanderlinde
"""
import argparse
import collections
import concurrent.futures
import datetime
import glob
import json
import os
import re
import struct
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gnss_cube_read as raw  # noqa: E402

TOOL_VERSION = 1
MANIFEST = "manifest.jsonl"
L0_ROWS = (
    "idx",
    "slot",
    "prn",
    "n_rec",
    "n_reanchor",
    "phi0",
    "w",
    "energy",
    "coh",
    "incoh",
)
# The checkout's own pointings file, or GNSS_CUBE_POINTINGS: a copy of this script run from outside
# a checkout must name the live file, or every row would land in l0/unknown/.
DEFAULT_POINTINGS = os.environ.get("GNSS_CUBE_POINTINGS") or os.path.normpath(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..",
        "..",
        "..",
        "config",
        "pointings.yaml",
    )
)


def h5py_mod():
    try:
        import h5py
    except ImportError:
        raise SystemExit(
            "h5py missing -- run with /home/kvand/gnss/venv/bin/python (venv-ft "
            "has no h5py)"
        )
    return h5py


def utc_day(t):
    return datetime.datetime.fromtimestamp(t, datetime.UTC).strftime("%Y%m%d")


def iso(t):
    return datetime.datetime.fromtimestamp(t, datetime.UTC).isoformat(
        timespec="milliseconds"
    )


def sender_name(chain):
    """'cx19//gnss0_bds_b2b_n2assemble' -> 'cx19_gnss0_bds_b2b_n2assemble' (a path component)."""
    host, _, stage = chain.partition("/")
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", host + "_" + stage.strip("/"))


# ---------------------------------------------------------------------------------------------
# pointings: declared epochs, never inferred from the data
# ---------------------------------------------------------------------------------------------
def load_pointings(path):
    """Tiny YAML-subset reader for the pointings file: a list of {id, from, to, ...} mappings.

    Returns sorted (t0, t1 or None, id); a missing file gives [].
    """
    if not os.path.exists(path):
        return []
    epochs, cur = [], None
    for line in open(path):
        s = line.split("#", 1)[0].rstrip()
        if not s.strip():
            continue
        m = re.match(r"^\s*-\s+(\w+):\s*(.*)$", s)
        if m:
            cur = {m.group(1): m.group(2).strip().strip('"')}
            epochs.append(cur)
            continue
        m = re.match(r"^\s+(\w+):\s*(.*)$", s)
        if m and cur is not None:
            cur[m.group(1)] = m.group(2).strip().strip('"')
    out = []
    for e in epochs:
        if "id" not in e or "from" not in e:
            continue
        t0 = datetime.datetime.fromisoformat(
            e["from"].replace("Z", "+00:00")
        ).timestamp()
        t1 = (
            datetime.datetime.fromisoformat(e["to"].replace("Z", "+00:00")).timestamp()
            if e.get("to") not in (None, "", "null", "~")
            else None
        )
        out.append((t0, t1, e["id"]))
    return sorted(out)


def pointing_at(epochs, t):
    for t0, t1, pid in epochs:
        if t >= t0 and (t1 is None or t < t1):
            return pid
    # An undeclared time goes under "unknown" in the path, visibly, rather than into a guessed
    # pointing: a map built from it is a map of an unknown pointing.
    return "unknown"


# ---------------------------------------------------------------------------------------------
# L0 writer
# ---------------------------------------------------------------------------------------------
class L0File:
    """One (pointing, sender, day) HDF5 file with append-only extensible datasets."""

    def __init__(self, h5py, path, h, utc0, utc0_source, pointing, day):
        self.h5py = h5py
        self.path = path
        new = not os.path.exists(path)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = h5py.File(path, "a")
        nb, ne = h["n_bin"], h["n_elem"]
        if new:
            a = self.f.attrs
            a["format"] = "gnss_cube_l0"
            a["tool_version"] = TOOL_VERSION
            a["chain"] = h["chain"]
            a["sender"] = sender_name(h["chain"])
            a["gpu"] = h["gpu"]
            a["n_bin"] = nb
            a["n_elem"] = ne
            a["bin_width"] = h["bin_width"]
            a["win_samples"] = h["win_samples"]
            a["sample_rate"] = h["sample_rate"]
            a["utc0"] = utc0
            a["utc0_source"] = utc0_source
            a["utc0_set"] = json.dumps([utc0])
            a["pointing"] = pointing
            a["day"] = day
            a["created"] = iso(time.time())
            a["cube_versions"] = json.dumps([h["version"]])
            a["source_files"] = json.dumps([])
            a["units"] = (
                "w: (record,channel) term count; energy: SUM replica energy; incoh: "
                "SUM |A|^2 (beam); coh: SUM A*rot referenced to phi0 (arc); all linear "
                "SUMS over the window's records, float32 as shipped"
            )
            w = self.f.create_group("win")
            self._mk(w, "idx", np.int64)
            self._mk(w, "utc", np.float64)
            self._mk(w, "wstart0", np.int64)
            self._mk(w, "wstart1", np.int64)
            self._mk(w, "dropped", np.int64)
            self._mk(w, "n_live", np.int32)
            self._mk(w, "freq_id_lo", np.int32, (nb,))
            self._mk(w, "freq_id_hi", np.int32, (nb,))
            r = self.f.create_group("rows")
            self._mk(r, "idx", np.int64)
            self._mk(r, "slot", np.int16)
            self._mk(r, "prn", np.int16)
            self._mk(r, "n_rec", np.int32)
            self._mk(r, "n_reanchor", np.int32)
            self._mk(r, "phi0", np.float64)
            self._mk(r, "w", np.float32, (nb,))
            self._mk(r, "energy", np.float32, (nb,))
            self._mk(r, "coh", np.complex64, (nb, ne))
            self._mk(r, "incoh", np.float32, (nb, ne))
        else:
            a = self.f.attrs
            for k, v in (
                ("n_bin", nb),
                ("n_elem", ne),
                ("win_samples", h["win_samples"]),
                ("sample_rate", h["sample_rate"]),
            ):
                if a[k] != v:
                    raise SystemExit(
                        f"{path}: existing file has {k}={a[k]}, frame says {v} -- "
                        f"the sender's geometry changed mid-day; refusing to mix"
                    )
            # A different utc0 (an F-engine re-base mid-day) is not refused: consumers read
            # absolute time (win/utc here, rows/utc0|utc1 in a rung; gnss_beam_cube.py never
            # reads the utc0 attribute), win/utc comes from each raw file's own utc0, and
            # utc0_set records every epoch seen. The guard against a stale epoch is the mtime
            # gate in cmd_compact; do not relax it to make a day fold.
        self.win = {
            k: []
            for k in (
                "idx",
                "utc",
                "wstart0",
                "wstart1",
                "dropped",
                "n_live",
                "freq_id_lo",
                "freq_id_hi",
            )
        }
        self.rows = {k: [] for k in L0_ROWS}
        self.versions = set(json.loads(self.f.attrs["cube_versions"]))
        prior = self.f.attrs.get("utc0_set")
        self.utc0_set = (
            set(json.loads(str(prior.decode() if isinstance(prior, bytes) else prior)))
            if prior is not None
            else {float(self.f.attrs["utc0"])}
        )
        self.utc0_set.add(float(utc0))
        self.sources = list(json.loads(self.f.attrs["source_files"]))
        self.folded = set(self.sources)  # the raw files whose rows are here already

    def _mk(self, g, name, dtype, inner=()):
        chunk = (
            4096
            if not inner
            else max(
                1,
                min(
                    1024,
                    (1 << 20) // max(1, int(np.prod(inner)) * np.dtype(dtype).itemsize),
                ),
            )
        )
        g.create_dataset(
            name,
            shape=(0,) + inner,
            maxshape=(None,) + inner,
            dtype=dtype,
            chunks=(chunk,) + inner,
        )

    def add(self, h, a, utc):
        live = np.nonzero(a["n_rec"] > 0)[0]
        # A packed frame read with expand=False holds only its live slots, each one's index in
        # the sender's frame in `slot`; a wire frame holds every slot at its own index.
        slots = a["slot"][live] if "slot" in a else live
        self.win["idx"].append(h["idx"])
        self.win["utc"].append(utc)
        self.win["wstart0"].append(h["wstart0"])
        self.win["wstart1"].append(h["wstart1"])
        self.win["dropped"].append(h["dropped"])
        self.win["n_live"].append(len(live))
        self.win["freq_id_lo"].append(np.array(a["freq_id_lo"], dtype=np.int32))
        self.win["freq_id_hi"].append(np.array(a["freq_id_hi"], dtype=np.int32))
        self.versions.add(h["version"])
        # The rows are copies: a view would hold the whole raw file's buffer until the flush.
        for p, slot in zip(live, slots):
            self.rows["idx"].append(h["idx"])
            self.rows["slot"].append(slot)
            self.rows["prn"].append(a["prn"][p])
            self.rows["n_rec"].append(a["n_rec"][p])
            self.rows["n_reanchor"].append(a["n_reanchor"][p])
            self.rows["phi0"].append(a["phi0"][p])
            self.rows["w"].append(a["w"][p].copy())
            self.rows["energy"].append(a["energy"][p].copy())
            # complex64 from the two float32 planes: re/im survive exactly (same 24-bit mantissa)
            self.rows["coh"].append(
                a["coh_re"][p].astype(np.float32)
                + 1j * a["coh_im"][p].astype(np.float32)
            )
            self.rows["incoh"].append(a["incoh"][p].copy())

    def flush(self, source_files):
        n = len(self.win["idx"])
        if n:
            for k, v in self.win.items():
                self._append(self.f["win"][k], np.asarray(v))
            for k, v in self.rows.items():
                self._append(self.f["rows"][k], np.asarray(v))
        for s in source_files:
            if s not in self.sources:
                self.sources.append(s)
        self.f.attrs["cube_versions"] = json.dumps(sorted(self.versions))
        self.f.attrs["utc0_set"] = json.dumps(sorted(self.utc0_set))
        self.f.attrs["source_files"] = json.dumps(self.sources)
        self.f.attrs["updated"] = iso(time.time())
        for k in self.win:
            self.win[k] = []
        for k in self.rows:
            self.rows[k] = []
        self.f.flush()
        return n

    @staticmethod
    def _append(ds, arr):
        if len(arr) == 0:
            return
        n0 = ds.shape[0]
        ds.resize(n0 + len(arr), axis=0)
        ds[n0:] = arr

    def close(self):
        self.f.close()


def _mtime(path):
    """A file another process removed between the listing and the stat sorts oldest."""
    try:
        return os.path.getmtime(path)
    except FileNotFoundError:
        return -1.0


def raw_files(rawdir, include_open):
    files = sorted(glob.glob(os.path.join(rawdir, "*.raw")))
    if not files:
        raise SystemExit(f"no .raw under {rawdir}")
    if not include_open:
        # The newest file is the one rawFileWrite is still appending to; the others are closed
        # (full, or left short by a writer restart, which makes them as complete as they will
        # ever be). Newest by mtime, not by name: a writer restarted with another file_name
        # sorts elsewhere, and the alphabetically last file could then be a closed one (never
        # folded) while the open one was folded early.
        files.remove(max(files, key=_mtime))
    return files


def l0_path(out, pid, snd, day, nb, ne, claimed):
    """The L0 file for one (pointing, sender, day) at this frame geometry. The plain
    <day>.h5 belongs to the first geometry that claims it -- the file's own attrs once it
    exists, else the first frame this run -- and any other geometry gets <day>_<nb>b<ne>e.h5,
    so two geometries never share a file. `claimed` caches the plain files' geometry."""
    d = os.path.join(out, "l0", pid, snd)
    plain = os.path.join(d, day + ".h5")
    g = claimed.get(plain)
    if g is None:
        if os.path.exists(plain):
            import h5py

            with h5py.File(plain, "r") as f:
                g = (int(f.attrs["n_bin"]), int(f.attrs["n_elem"]))
        else:
            g = (nb, ne)
        claimed[plain] = g
    if g == (nb, ne):
        return plain
    return os.path.join(d, "%s_%db%de.h5" % (day, nb, ne))


class ReadPace:
    """Holds the raw reads to a long-run average of `mbps` MB/s (0: unpaced): each file waits
    until the bytes started so far fit the budget, so the archive host's link keeps room."""

    def __init__(self, mbps):
        self.rate = mbps * 1e6
        self.t0 = time.time()
        self.started = 0

    def take(self, nbytes):
        if self.rate > 0:
            time.sleep(max(0.0, self.started / self.rate - (time.time() - self.t0)))
        self.started += nbytes

    def wait(self, path):
        self.take(os.path.getsize(path))


def read_frames(path):
    """The frames of one raw file, or the exception that kept them from being read: the disk's, or
    iter_frames's on a bad version or length."""
    try:
        return list(raw.iter_frames(path, expand=False))
    except (SystemExit, KeyError, ValueError, struct.error, OSError) as e:
        return e


def prefetched(paths, readers, mbps=0.0):
    """(path, read_frames) for each path in order, with up to `readers` files read and parsed ahead
    on threads. Reading the raw store is the bound (a 356 MB file takes ~17 s cold, its fold
    ~2 s), and parallel reads raise its throughput."""
    pace = ReadPace(mbps)
    if readers <= 1:
        for p in paths:
            pace.wait(p)
            yield p, read_frames(p)
        return
    with concurrent.futures.ThreadPoolExecutor(readers) as ex:
        it = iter(paths)
        ahead = collections.deque()
        for p in it:
            pace.wait(p)
            ahead.append((p, ex.submit(read_frames, p)))
            if len(ahead) == readers:
                break
        while ahead:
            p, fut = ahead.popleft()
            nxt = next(it, None)
            if nxt is not None:
                pace.wait(nxt)
                ahead.append((nxt, ex.submit(read_frames, nxt)))
            yield p, fut.result()


def frame_utc(h, utc0):
    return utc0 + h["wstart0"] / h["sample_rate"]


def load_manifest(root):
    """{raw file name: entry}. The manifest is a log, one JSON object per line ({"file": name,
    ...entry}) appended as files are folded or refused, the last line for a name winning. A
    manifest.json (the whole dict, from before the log) is read while no log exists. The text
    after the last newline is left out: a kill mid-append tears it, and the writer may be
    appending while another process reads."""
    d = os.path.join(root, "l0")
    p = os.path.join(d, MANIFEST)
    if not os.path.exists(p):
        old = os.path.join(d, "manifest.json")
        return json.load(open(old)) if os.path.exists(old) else {}
    m = {}
    with open(p) as fh:
        lines = fh.read().split("\n")
    for i, line in enumerate(lines[:-1]):
        try:
            e = json.loads(line)
        except ValueError:
            raise SystemExit(f"{p}: line {i + 1} is not a manifest entry")
        m[e.pop("file")] = e
    return m


def manifest_lines(m):
    return "".join(
        json.dumps(dict(file=k, **v), sort_keys=True) + "\n" for k, v in m.items()
    )


def open_manifest(root):
    """load_manifest for the one writer, with the log ready to append to: written whole from a
    manifest.json, or cut back to its last newline after a torn append. A migrated manifest.json
    is kept as manifest.json.migrated, and manifest.json is left holding a line that is not JSON:
    a compactor from before the log then stops instead of folding every raw file again."""
    d = os.path.join(root, "l0")
    p = os.path.join(d, MANIFEST)
    m = load_manifest(root)
    if not os.path.exists(p):
        os.makedirs(d, exist_ok=True)
        with open(p + ".tmp", "w") as fh:
            fh.write(manifest_lines(m))
        os.replace(p + ".tmp", p)
        old = os.path.join(d, "manifest.json")
        if os.path.exists(old):
            os.replace(old, old + ".migrated")
            with open(old, "w") as fh:
                fh.write(f"moved to {MANIFEST}\n")
        return m
    with open(p, "rb+") as fh:
        n = fh.seek(0, os.SEEK_END)
        fh.seek(max(0, n - 65536))
        tail = fh.read()
        nl = tail.rfind(b"\n")
        if nl < 0 and n > len(tail):
            raise SystemExit(f"{p}: no newline in its last {len(tail)} B")
        end = n - len(tail) + nl + 1
        if end < n:
            print(f"{p}: cut a torn last line ({n - end} B)", file=sys.stderr)
            fh.truncate(end)
    return m


def save_manifest(root, entries):
    """Append entries ({name: entry}) to the log in one write."""
    if entries:
        with open(os.path.join(root, "l0", MANIFEST), "a") as fh:
            fh.write(manifest_lines(entries))


def phase_stage(args, h5py):
    """The phase stage (gnss_cube_phase.py) when --phase-model names its inputs, else None."""
    model = getattr(args, "phase_model", None)
    if not model:
        return None
    try:
        import gnss_cube_phase as gp

        pos, bands = gp.load_inputs(args.phase_positions, model)
        return gp.PhaseStage(
            h5py,
            args.out,
            pos,
            bands,
            gp.archive_geometry(),
            el_min_deg=args.phase_el_min,
            log=lambda m: print(m, file=sys.stderr, flush=True),
        )
    except Exception as e:  # noqa: BLE001  the fold runs without its side product
        print(f"phase stage OFF for this pass: {e!r}", file=sys.stderr, flush=True)
        return None


def power_stage(args):
    """The power stage (gnss_cube_power.py) when --power-spool names its directory, else None."""
    root = getattr(args, "power_spool", None)
    if not root:
        return None
    try:
        import gnss_cube_power as gpw

        skip = [x for x in (getattr(args, "power_spool_skip", None) or "").split(",") if x]
        return gpw.PowerSpool(
            root, log=lambda m: print(m, file=sys.stderr, flush=True), skip=skip
        )
    except Exception as e:  # noqa: BLE001  the fold runs without its side product
        print(f"power stage OFF for this pass: {e!r}", file=sys.stderr, flush=True)
        return None


def cmd_compact(args):
    h5py = h5py_mod()
    epochs = load_pointings(args.pointings)
    if not epochs:
        print(
            f"no pointing epochs in {args.pointings}; files go under l0/unknown/",
            file=sys.stderr,
        )
    manifest = open_manifest(args.out)
    unsaved = {}  # entries since the last save

    def record(key, entry):
        manifest[key] = unsaved[key] = entry

    def save():
        save_manifest(args.out, unsaved)
        unsaved.clear()

    files = raw_files(args.raw, args.include_open)
    todo = []
    reskipped = 0
    for p in files:
        try:
            st = os.stat(p)
        except FileNotFoundError:
            continue  # removed since the listing (a sweep of folded raw files)
        key = os.path.basename(p)
        prev = manifest.get(key)
        if prev and prev["size"] == st.st_size and not args.redo:
            if not prev.get("refused"):
                if prev.get("mtime") is not None and abs(prev["mtime"] - st.st_mtime) >= 1:
                    # Another file under a folded name (an archiver numbering from 0 again): L0
                    # keys its sources by name and would take nothing of it, so it is left, and
                    # cube_spool.py, which compares the mtime too, does not set it aside.
                    print(
                        f"{key}: REUSED NAME: another file of this name was folded (mtime "
                        f"{iso(prev['mtime'])}, this one {iso(st.st_mtime)}). SKIPPED; left alone",
                        file=sys.stderr,
                    )
                continue
            # A recorded refusal is skipped only while size and mtime both match: an in-place
            # repair of a stale epoch would likely keep the size, so a touched file is retried.
            if prev.get("mtime") == st.st_mtime:
                reskipped += 1
                continue
        if (
            prev
            and prev["size"] != st.st_size
            and not args.redo
            and not prev.get("refused")
            and prev.get("note") != "empty"
        ):
            # Grew since it was folded: rows already in L0 cannot be removed, and folding the
            # whole file again would duplicate them. Only the newest file is open, so this
            # follows an earlier --include-open on it. --redo folds it again (its help requires
            # the L0 to be deleted first); a refused or empty file has nothing in L0 and is
            # retried.
            print(
                f"{key}: size {prev['size']} -> {st.st_size} since it was compacted "
                f"(--include-open earlier?). SKIPPED; to fold it again, delete its day's L0, "
                f"remove every l0/manifest.jsonl line naming that day's raw files and run "
                f"compact again.",
                file=sys.stderr,
            )
            continue
        todo.append(p)
    if not todo:
        print("nothing to do")
        return
    if args.newest_first:
        todo.reverse()
    deferred = 0
    if args.max_files and len(todo) > args.max_files:
        deferred = len(todo) - args.max_files
        todo = todo[: args.max_files]
    print(
        f"{len(todo)} raw file(s) to fold into {args.out}/l0"
        + (", newest first" if args.newest_first else "")
        + (f"; {deferred} left for later passes (--max-files)" if deferred else "")
    )

    stage = phase_stage(args, h5py)
    power = power_stage(args)
    open_files = {}  # (pointing, sender, day, n_bin, n_elem) -> L0File
    claimed = {}  # plain L0 path -> (n_bin, n_elem) it holds
    stats = dict(frames=0, rows=0, files=0, refused=0, unread=0)
    t_start = time.time()
    batch_sources = []

    def flush_all():
        n = 0
        for lf in open_files.values():
            n += lf.flush(batch_sources)
        batch_sources.clear()
        if stage:
            stage.flush()
        if power:
            power.flush()
        return n

    file_days = set()  # the days the last folded file wrote
    for i, (path, frames) in enumerate(
        prefetched(todo, args.readers, getattr(args, "max_read_mbps", 0.0))
    ):
        key = os.path.basename(path)
        if isinstance(frames, BaseException):
            # Not recorded, so the file stays where it is and is tried again: only a person can
            # say what it is, and the files after it must not wait for that.
            print(f"✗ {key}: cannot be read ({frames!r}); left alone", file=sys.stderr)
            stats["unread"] += 1
            continue
        st = os.stat(path)
        if not frames:
            record(
                key, dict(size=st.st_size, mtime=st.st_mtime, frames=0, note="empty")
            )
            continue
        # -- epoch: from the frames, gated against the file's mtime -----------------------------
        per_frame_utc0 = [h["utc0"] for h, _ in frames if h.get("utc0")]
        if not per_frame_utc0:
            print(
                f"✗ {key}: v2 frames carry no utc0 -- REFUSED (an archive dated by guess is "
                f"worse than one not dated)",
                file=sys.stderr,
            )
            record(
                key,
                dict(
                    size=st.st_size,
                    mtime=st.st_mtime,
                    frames=len(frames),
                    refused="no utc0 in frames",
                    done=iso(time.time()),
                ),
            )
            stats["refused"] += 1
            continue
        # utc0 changes only at an F-engine re-base, and senders cross one at different times,
        # so no single epoch dates every frame of a file that holds two.
        n_utc0 = len(set(per_frame_utc0))
        if n_utc0 > 1:
            print(
                f"✗ {key}: frames carry {n_utc0} distinct utc0 (an F-engine re-base inside the "
                f"file) -- REFUSED",
                file=sys.stderr,
            )
            record(
                key,
                dict(
                    size=st.st_size,
                    mtime=st.st_mtime,
                    frames=len(frames),
                    refused=f"frames carry {n_utc0} distinct utc0 (re-base inside the file)",
                    done=iso(time.time()),
                ),
            )
            stats["refused"] += 1
            continue
        utc0, src = float(per_frame_utc0[-1]), "frame"
        last_utc = max(frame_utc(h, utc0) for h, _ in frames)
        gap = st.st_mtime - last_utc
        if not (-args.mtime_tol <= gap <= args.mtime_tol):
            print(
                f"✗ {key}: last window dated {iso(last_utc)} but the file was last written "
                f"{iso(st.st_mtime)} ({gap:+.1f} s): the epoch ({src} utc0={utc0!r}) does not "
                f"describe this file. REFUSED.",
                file=sys.stderr,
            )
            # Record the refusal: the verdict depends only on the file's frames and mtime, so
            # without it every pass would re-read every refused file for the same answer.
            # --redo retries, and the end-of-run line reports how many were skipped.
            record(
                key,
                dict(
                    size=st.st_size,
                    mtime=st.st_mtime,
                    frames=len(frames),
                    refused="epoch does not describe file (mtime gate)",
                    utc0=utc0,
                    utc0_source=src,
                    gap_s=gap,
                    done=iso(time.time()),
                ),
            )
            stats["refused"] += 1
            continue
        file_days = set()
        there = 0  # frames already in L0
        for h, a in frames:
            utc = frame_utc(h, utc0)
            day = utc_day(utc)
            file_days.add(day)
            pid = pointing_at(epochs, utc)
            snd = sender_name(h["chain"])
            k = (pid, snd, day, h["n_bin"], h["n_elem"])
            lf = open_files.get(k)
            if lf is None:
                path = l0_path(
                    args.out, pid, snd, day, h["n_bin"], h["n_elem"], claimed
                )
                if not path.endswith(day + ".h5"):
                    print(
                        f"{snd} {day}: geometry {h['n_bin']} bins x {h['n_elem']} elements "
                        f"differs from the day file's; continuing in {os.path.basename(path)}",
                        file=sys.stderr,
                    )
                lf = L0File(h5py, path, h, utc0, src, pid, day)
                open_files[k] = lf
            if key in lf.folded:
                # A fold was killed after it wrote this L0 file and before the manifest line.
                # phase12, written after L0, may lack these windows then. Its wmask shows that;
                # windows added twice would show only as an nwin above the bits of wmask.
                there += 1
                continue
            lf.add(h, a, utc)
            if stage:
                stage.add(h, a, utc, pid, snd, day)
            if power:
                power.add(h, a, utc, pid, snd, day)
            stats["frames"] += 1
        if there:
            print(
                f"{key}: {there} of its {len(frames)} frames are in L0 from a fold that was "
                f"killed before its manifest line; not added again, nor to phase12",
                file=sys.stderr,
            )
        batch_sources.append(key)
        record(
            key,
            dict(
                size=st.st_size,
                mtime=st.st_mtime,
                frames=len(frames),
                utc0=utc0,
                utc0_source=src,
                first_utc=frame_utc(frames[0][0], utc0),
                last_utc=last_utc,
                done=iso(time.time()),
            ),
        )
        stats["files"] += 1
        if (i + 1) % args.batch == 0 or i + 1 == len(todo):
            stats["rows"] += sum(len(lf.rows["idx"]) for lf in open_files.values())
            flush_all()
            save()
            el = time.time() - t_start
            print(
                f"  {i + 1}/{len(todo)} raw files, {stats['frames']} frames, "
                f"{len(open_files)} L0 files open, {el:.0f} s "
                f"({stats['frames'] / max(el, 1e-9):.0f} frames/s)",
                flush=True,
            )
            # Close the files of days the last raw file did not write, to keep handles
            # bounded in either order (--newest-first walks the days backwards); a later row
            # for one of them reopens it for append.
            for k in [k for k in open_files if k[2] not in file_days]:
                open_files.pop(k).close()
    # A todo list that ends on an empty or refused file `continue`s past the batch block, so
    # the rows folded since the last flush are written here, before the manifest marks their
    # files done.
    if batch_sources:
        stats["rows"] += sum(len(lf.rows["idx"]) for lf in open_files.values())
        flush_all()
    for lf in open_files.values():
        lf.close()
    # Save unconditionally: a refused or empty file `continue`s past the batch block above, so
    # a pass that only refused would otherwise never persist its refusals.
    save()
    el = time.time() - t_start
    print(
        f"done: {stats['files']} raw files, {stats['frames']} frames, {stats['rows']} live rows "
        f"in {el:.0f} s; {stats['refused']} refused"
        + (f"; {stats['unread']} NOT READABLE, left alone" if stats["unread"] else "")
        + (
            f"; {reskipped} previously-refused skipped (--redo to retry)"
            if reskipped
            else ""
        )
    )
    if stage:
        stage.close()
        print(stage.summary())
    if power:
        power.close()
        print(power.summary())


# ---------------------------------------------------------------------------------------------
# ls
# ---------------------------------------------------------------------------------------------
def expand_h5(paths):
    out = []
    for p in paths:
        if os.path.isdir(p):
            out += sorted(glob.glob(os.path.join(p, "**", "*.h5"), recursive=True))
        else:
            out += sorted(glob.glob(p))
    if not out:
        raise SystemExit("no .h5 matched")
    return out


def cmd_ls(args):
    """Completeness per L0 file, with every hole attributed.

    Three faults look alike in one file's window index and are told apart here:
      sender dropped   the frame's cumulative `dropped` rose across the gap: the assembler's
                       output buffer was full (tracker outran the archive), the node's fault;
      host-wide        every file of that host that covers the gap has a gap there: the node
                       was down or restarting, not a loss in the recording chain;
      downstream       only this sender, counter flat: bufferSend drop_frames, the network, or
                       the archiver -- the recording chain's fault, and the one worth chasing.
    """
    h5py = h5py_mod()
    files = expand_h5(args.paths)
    info = []
    for p in files:
        with h5py.File(p, "r") as f:
            idx = f["win/idx"][:]
            if len(idx) == 0:
                info.append((p, None))
                continue
            order = np.argsort(idx)
            d = dict(
                idx=idx[order],
                dropped=f["win/dropped"][:][order],
                utc=f["win/utc"][:][order],
                nrows=f["rows/idx"].shape[0],
                host=str(f.attrs["sender"]).split("_", 1)[0],
            )
            dd = np.diff(d["idx"])
            d["gaps"] = {
                (int(d["idx"][j]), int(d["idx"][j + 1])): int(
                    d["dropped"][j + 1] - d["dropped"][j]
                )
                for j in np.nonzero(dd > 1)[0]
            }
            info.append((p, d))
    # Host-wide: every file of the host whose window range covers the gap (at least two, this
    # one included) has a gap there. Edges never match exactly (senders close their last window
    # a second apart, and GPU-1 stages start a few windows after GPU-0 at a restart), so two
    # gaps agree when they overlap by >= 80% of the longer one. A file that does not cover the
    # gap gets no vote: having no windows there is no evidence that the sender was fine.
    by_host = {}
    for p, d in info:
        if d:
            by_host.setdefault(d["host"], []).append(
                (int(d["idx"][0]), int(d["idx"][-1]), list(d["gaps"]))
            )

    def is_hostwide(host, a, b):
        others = [g for i0, i1, g in by_host.get(host, []) if i0 <= a and i1 >= b]
        if len(others) < 2:
            return False

        def same(a2, b2):
            ov = min(b, b2) - max(a, a2)
            return ov >= 0.8 * max(b - a, b2 - a2)

        return all(any(same(a2, b2) for a2, b2 in g) for g in others)

    print(
        f"{'file':<58} {'wins':>6} {'span':>6} {'holes':>5} {'sdrop':>5} {'rows':>8} "
        f"{'live/w':>6} {'MB':>7}  first .. last (UTC)"
    )
    tot = dict(holes=0, sdrop=0, hostwide=0, downstream=0)
    for p, d in info:
        name = os.path.relpath(p, args.rel) if args.rel else p
        if d is None:
            print(f"{name:<58} empty")
            continue
        idx, dropped, utc = d["idx"], d["dropped"], d["utc"]
        span = int(idx[-1] - idx[0] + 1)
        uniq = len(np.unique(idx))
        holes = span - uniq
        sdrop = int(dropped[-1] - dropped[0])
        mb = os.path.getsize(p) / 1e6
        print(
            f"{name:<58} {uniq:>6} {span:>6} {holes:>5} {sdrop:>5} {d['nrows']:>8} "
            f"{d['nrows'] / max(uniq, 1):>6.2f} {mb:>7.1f}  {iso(utc[0])[11:23]} .. {iso(utc[-1])[11:23]}"
        )
        if uniq != len(idx):
            print(
                f"   {len(idx) - uniq} DUPLICATE window(s) -- a raw file folded twice?"
            )
        tot["holes"] += holes
        tot["sdrop"] += sdrop
        pos = {int(v): k for k, v in enumerate(idx)}
        for (a, b), sd in sorted(d["gaps"].items()):
            n = b - a - 1
            if sd:
                kind = f"sender dropped {sd}"
            elif is_hostwide(d["host"], a, b):
                kind, tot["hostwide"] = (
                    "host-wide (node down/restart)",
                    tot["hostwide"] + n,
                )
            else:
                kind, tot["downstream"] = (
                    "DOWNSTREAM (transport/archiver)",
                    tot["downstream"] + n,
                )
            if args.gaps or kind.startswith("DOWNSTREAM"):
                print(
                    f"   gap {n:>5} win after idx {a} ({iso(utc[pos[a]])[11:19]})  {kind}"
                )
    print(
        f"\nholes {tot['holes']}: host-wide {tot['hostwide']}, downstream {tot['downstream']}, "
        f"sender-side drops {tot['sdrop']} (never added: different faults)"
    )


# ---------------------------------------------------------------------------------------------
# rung
# ---------------------------------------------------------------------------------------------
def paced_read(ds, pace, chunk_bytes=64 << 20):
    """A whole dataset, read in row slices of ~chunk_bytes, each waiting on `pace`."""
    out = np.empty(ds.shape, ds.dtype)
    step = max(1, chunk_bytes // max(1, out[:1].nbytes))
    for i in range(0, len(out), step):
        pace.take(out[i : i + step].nbytes)
        ds.read_direct(out, np.s_[i : i + step], np.s_[i : i + step])
    return out


# The rung's phase reference (rung_reference). K is judged above its noise floor: an input
# counts as carrying the signal while (K - floor) is within REF_NEAR of the best input's;
# with the best K less than REF_WEAK above the floor no input stands out from the noise and
# the file's cohref is flagged weak.
REF_NEAR = 0.75
REF_WEAK = 0.10
REF_BLOCKS = 300
REF_BLOCK_N = 12
REF_CHUNKS = 8


def rung_reference(rows, max_blocks=REF_BLOCKS):
    """(ref, K, info): the input cohref is formed against, and every input's K.

    cohref multiplies each window by conj(coh[ref]) before the block sum, so ref must carry
    the signal in every window. K[r] says how well a block's windows add against input r:

        K[r] = SUM |SUM_k u[e] conj(u[r])| / SUM (windows in the sum),   u = coh / |coh|

    summed over a sample of blocks (REF_BLOCK_N windows of one slot and prn), over the bins
    and over the other inputs e. It needs no geometry and no model. An input with the signal
    keeps a large share (0.63-0.67 for GPS L5 on 2026-12-17); one without it falls to the
    noise floor, sqrt(pi / 4n) for n windows (0.27; measured 0.31-0.37), however much power
    it has. Only phases enter, so a window in which one input is far stronger than the rest
    counts as any other.

    level = what an input with the signal keeps above the floor: the median of the best
    quarter of the inputs over the whole sample (never one input's luck). q[r] = (K - floor)
    / level. An input can lose or gain the signal inside a day, so the sample is also judged
    in up to REF_CHUNKS stretches of the file, each against the median of the inputs still
    held good, with allowance for that stretch's noise; q is the lowest ratio met.
    ref = the FIRST input held good throughout, so the reference holds the signal through the
    file and stays the same input from file to file while that input is healthy; its change
    shows when it is not. (Until 2026-12-22 ref was the input with the largest summed incoh.
    On 12-17 that chose dish 34, which had no signal that morning and was the brightest
    input by the next, and cohref lost almost half its sensitivity.)

    weak: level < REF_WEAK. The signal in one window of one input is then too faint for any
    reference to make a good cohref. The stretches are too noisy to judge at that level, so
    ref is the first input within REF_NEAR of the level over the whole sample and low is
    left empty. A file with no block to judge by, or with no input good throughout, is weak
    too (ref = the brightest input, or the best there is).

    info: blocks (sampled), n_win (mean windows per sampled block), floor, level, q (per
    input), low (inputs not held good: without the signal, or with little of it, in some
    stretch), weak."""
    R, ne = len(rows["idx"]), rows["coh"].shape[2]
    ep = np.asarray(rows["ep"], np.int64) if "ep" in rows else np.zeros(R, np.int64)
    key = np.stack(
        [ep, rows["idx"].astype(np.int64) // REF_BLOCK_N, rows["slot"], rows["prn"]],
        axis=1,
    )
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    ok = np.flatnonzero(cnt >= max(2, min(8, cnt.max())))
    if not len(ok):
        ref = int(np.argmax(rows["incoh"].sum(axis=(0, 1))))
        none, zero = np.zeros(0, np.int64), np.zeros(ne, np.float32)
        info = dict(blocks=0, n_win=0.0, floor=0.0, level=0.0, q=zero, low=none)
        return ref, zero, dict(info, weak=True)
    pick = ok[
        np.unique(np.linspace(0, len(ok) - 1, min(len(ok), max_blocks)).astype(int))
    ]
    sel = np.flatnonzero(np.isin(inv, pick))
    sel = sel[np.argsort(inv[sel], kind="stable")]
    cut = np.flatnonzero(np.r_[True, inv[sel][1:] != inv[sel][:-1], True])
    nch = max(1, min(REF_CHUNKS, len(pick) // 25))
    num, den, rnd = np.zeros((nch, ne)), np.zeros((nch, ne)), np.zeros((nch, 2))
    for i, (a, b) in enumerate(zip(cut[:-1], cut[1:])):
        j = i * nch // len(pick)
        c = rows["coh"][np.sort(sel[a:b])].astype(np.complex64)
        mag = np.abs(c)
        live = (mag > 0).astype(np.float32).transpose(1, 2, 0)
        u = (c / np.maximum(mag, 1e-30)).transpose(1, 2, 0)
        # [bin, e, r]: the block's sum of u[e] conj(u[r]), and how many windows went into it
        m = np.abs(u @ np.conj(u).transpose(0, 2, 1))
        n = live @ live.transpose(0, 2, 1)
        num[j] += m.sum(axis=(0, 1)) - np.einsum("bee->e", m)
        den[j] += n.sum(axis=(0, 1)) - np.einsum("bee->e", n)
        # what unit phasors with random phases keep: mean |sum of n| = sqrt(pi n) / 2
        rnd[j] += np.sqrt(np.pi * (b - a)) / 2, b - a
    K = (num.sum(0) / np.maximum(den.sum(0), 1e-30)).astype(np.float32)
    floor = float(rnd[:, 0].sum() / rnd[:, 1].sum())
    level = float(np.median(np.sort(K - floor)[-max(1, ne // 4) :]))
    weak = level < REF_WEAK
    q = (K - floor) / max(level, 1e-30)
    good = q >= REF_NEAR
    if not weak:
        above = num / np.maximum(den, 1e-30) - (rnd[:, 0] / rnd[:, 1])[:, None]
        for a in above if nch > 1 else ():
            if not good.any():
                break
            h = float(np.median(a[good]))
            if h < 0.5 * level:
                continue  # the signal itself is faint in this stretch: no verdict from it
            spread = 1.4826 * float(np.median(np.abs(a[good] - h)))
            q = np.minimum(q, a / h)
            good &= a >= min(REF_NEAR * h, h - 5 * spread)
    near = np.flatnonzero(good)
    info = dict(
        blocks=len(pick),
        n_win=float(cnt[pick].mean()),
        floor=floor,
        level=level,
        q=q.astype(np.float32),
        low=np.flatnonzero(~good) if not weak else np.zeros(0, np.int64),
        weak=bool(weak or not len(near)),
    )
    return int(near[0] if len(near) else np.argmax(q)), K, info


def rung_rows(ns, rows, ref):
    """{n: (uk, out)}: the L0 rows summed per (epoch, block = idx // n, slot, prn) for each n,
    uk in sorted key order. A prn change inside a block makes a second row. The sums are a
    sparse group-indicator matrix times the rows in float64: each group sums in file order, the
    same sums np.add.at makes, ~4x faster. Each per-row quantity is built once for every n.

    rows["ep"] (optional, default one epoch) numbers the F-engine start each row's window
    counts from: idx restarts there, so blocks of two epochs with the same idx // n are
    different blocks, hours apart. rows["utc"] (optional), each row's window UTC, gives
    out["utc0"], out["utc1"]: the first and last window of the rung row, and out["utc_mean"]:
    the mean over the windows it holds (not (utc0 + utc1) / 2 when windows are missing). All
    three are window STARTS: an unsteered sum has to be steered at utc_mean + half a window."""
    import scipy.sparse

    R = len(rows["idx"])
    idx = rows["idx"].astype(np.int64)
    ep = np.asarray(rows["ep"], np.int64) if "ep" in rows else np.zeros(R, np.int64)
    res = {}
    for n in ns:
        key = np.stack([ep, idx // n, rows["slot"], rows["prn"]], axis=1)
        uk, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.ravel()
        m = len(uk)
        out = dict(
            blk=uk[:, 1],
            slot=uk[:, 2].astype(np.int16),
            prn=uk[:, 3].astype(np.int16),
            idx0=np.full(m, np.iinfo(np.int64).max, np.int64),
            idx1=np.full(m, -1, np.int64),
            n_win=np.bincount(inv, minlength=m).astype(np.int32),
            n_rec=np.zeros(m, np.int64),
            n_reanchor=np.zeros(m, np.int64),
        )
        np.minimum.at(out["idx0"], inv, idx)
        np.maximum.at(out["idx1"], inv, idx)
        np.add.at(out["n_rec"], inv, rows["n_rec"])
        np.add.at(out["n_reanchor"], inv, rows["n_reanchor"])
        if "utc" in rows:
            out["utc0"] = np.full(m, np.inf)
            out["utc1"] = np.full(m, -np.inf)
            np.minimum.at(out["utc0"], inv, rows["utc"])
            np.maximum.at(out["utc1"], inv, rows["utc"])
            # about the first window, so the mean keeps the microseconds
            dt = np.zeros(m)
            np.add.at(dt, inv, rows["utc"] - out["utc0"][inv])
            out["utc_mean"] = out["utc0"] + dt / out["n_win"]
        group = scipy.sparse.csr_matrix((np.ones(R), (inv, np.arange(R))), shape=(m, R))
        res[n] = (uk, out, group)

    def add(name, per_row):
        for uk, out, group in res.values():
            sums = group @ per_row.reshape(R, -1)
            out[name] = sums.reshape((len(uk),) + per_row.shape[1:])

    for k in ("w", "energy", "incoh"):
        add(k, rows[k].astype(np.float64))
    c = rows["coh"]
    add("cohpow", c.real.astype(np.float64) ** 2 + c.imag.astype(np.float64) ** 2)
    c = c.astype(np.complex128)
    add("cohref", c * np.conj(c[:, :, ref : ref + 1]))
    return {n: (uk, out) for n, (uk, out, _) in res.items()}


def cmd_rung(args):
    """Rungs for each L0 file, every n in args.n from one read. The file is opened without HDF5
    locking, so a cut never blocks the compactor; a file modified during its cut is not written
    and is cut again by the next run."""
    h5py = h5py_mod()
    pace = ReadPace(args.max_read_mbps)
    for p in expand_h5(args.files):
        rel = (
            os.path.relpath(p, os.path.join(args.l0_root, "l0"))
            if args.l0_root
            else os.path.basename(p)
        )
        dsts = {n: os.path.join(args.out, f"rung{n}", rel) for n in args.n}
        mtime = os.path.getmtime(p)
        if args.skip_done and all(
            os.path.exists(d) and os.path.getmtime(d) >= mtime for d in dsts.values()
        ):
            continue
        with h5py.File(p, "r", locking=False) as f:
            a = dict(f.attrs)
            if a.get("format") != "gnss_cube_l0":
                raise SystemExit(f"{p}: not an L0 file (format={a.get('format')!r})")
            if len(f["rows/idx"]) == 0:
                print(f"{p}: no rows")
                continue
            rows = {
                k: paced_read(f["rows/" + k], pace)
                for k in ("idx", "slot", "prn", "n_rec", "n_reanchor", "w", "energy")
                + ("coh", "incoh")
            }
            rows["slot"] = rows["slot"].astype(np.int64)
            rows["prn"] = rows["prn"].astype(np.int64)
            widx = f["win/idx"][:]
            wutc = f["win/utc"][:]
            wstart0 = f["win/wstart0"][:]
            n_live = f["win/n_live"][:] if "n_live" in f["win"] else None
            fid_lo, fid_hi = f["win/freq_id_lo"][0], f["win/freq_id_hi"][0]
        if os.path.getmtime(p) != mtime:
            print(f"{p}: modified during the cut, not written")
            continue
        # -- each row's window, by position, and the F-engine epoch its idx counts from ----------
        # idx restarts at an F-engine start: a day with two starts holds windows hours apart
        # with the same idx, so neither the block nor the time may come from idx alone.
        try:
            wpos = raw.l0_row_windows(widx, n_live, rows["idx"], p)
        except ValueError as e:
            print(f"{e}: not written")
            continue
        fe_utc0, wep = np.unique(
            np.round(wutc - wstart0 / float(a["sample_rate"]), 3), return_inverse=True
        )
        wep = wep.ravel()
        # the exact utc0 of each epoch, from the file's own list where it has the epoch
        known = np.array(sorted(json.loads(a.get("utc0_set", "[]"))), float)
        if len(known):
            near = known[np.abs(known[None] - fe_utc0[:, None]).argmin(axis=1)]
            fe_utc0 = np.where(np.abs(near - fe_utc0) < 2e-3, near, fe_utc0)
        rows["ep"], rows["utc"] = wep[wpos], wutc[wpos]
        # -- reference element: the first input the block sums stay coherent against -------------
        ref, ref_k, ref_info = rung_reference(rows)
        for n, (uk, out) in rung_rows(args.n, rows, ref).items():
            dst = dsts[n]
            m = len(uk)
            # row time: UTC of the row's first and last window; fe_utc0: the epoch blk counts from
            utc0, utc1 = out.pop("utc0"), out.pop("utc1")
            out["fe_utc0"] = fe_utc0[uk[:, 0]]
            # windows present per (epoch, block), for completeness
            ub, cnt = np.unique(
                np.stack([wep, widx // n], axis=1), axis=0, return_counts=True
            )
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if os.path.exists(dst):
                os.remove(dst)
            # Written under a temporary name and renamed when complete: cubecompact_loop.sh
            # counts the rung files that exist, so a cut killed mid-file must leave none.
            tmp = dst + ".tmp"
            with h5py.File(tmp, "w") as g:
                for k, v in a.items():
                    g.attrs[k] = v
                g.attrs["format"] = f"gnss_cube_rung"
                g.attrs["rung_n"] = n
                g.attrs["ref_elem"] = ref
                g.attrs["ref_rule"] = (
                    "first input with K - floor >= %.2f of the level of the inputs with the "
                    "signal, in every stretch of the file; K = share of amplitude kept by a "
                    "%d-window sum of unit phasors against the input (rung_reference)"
                    % (REF_NEAR, REF_BLOCK_N)
                    if ref_info["blocks"]
                    else "largest summed incoh (no block to judge K by)"
                )
                g.attrs["ref_k"] = float(ref_k[ref])
                g.attrs["ref_k_all"] = ref_k
                g.attrs["ref_k_floor"] = ref_info["floor"]
                g.attrs["ref_k_level"] = ref_info["level"]
                g.attrs["ref_q_all"] = ref_info["q"]
                g.attrs["ref_k_blocks"] = ref_info["blocks"]
                g.attrs["ref_k_n_win"] = ref_info["n_win"]
                g.attrs["ref_low"] = ref_info["low"].astype(np.int16)
                g.attrs["ref_weak"] = int(ref_info["weak"])
                g.attrs["source_l0"] = p
                # The covering channels, from the L0 window table (constant over a file unless
                # the F-engine was reconfigured mid-day): a rung has no window table of its own.
                g.attrs["freq_id_lo"] = fid_lo
                g.attrs["freq_id_hi"] = fid_hi
                g.attrs["created"] = iso(time.time())
                g.attrs["units"] = (
                    "SUMS over the block's windows of the L0 sums (accumulated in float64, "
                    "stored float32; cohref complex64); cohpow = "
                    "SUM |coh|^2 per window; cohref = SUM coh[e]*conj(coh[ref_elem]) "
                    "-- the per-element relative response, blind to the per-window "
                    "phase reference; n_win = windows with this (slot, prn) present; "
                    "blk = idx // rung_n counts from the F-engine start fe_utc0 (UTC of "
                    "sample 0), so a block is (fe_utc0, blk), not blk alone"
                )
                b = g.create_group("blk")
                b.create_dataset("blk", data=ub[:, 1])
                b.create_dataset("fe_utc0", data=fe_utc0[ub[:, 0]])
                b.create_dataset("n_win_present", data=cnt.astype(np.int32))
                r = g.create_group("rows")
                r.create_dataset("utc0", data=utc0)
                r.create_dataset("utc1", data=utc1)
                for k, v in out.items():
                    if k in ("w", "energy", "incoh", "cohpow"):
                        v = v.astype(np.float32)
                    if k == "cohref":
                        v = v.astype(np.complex64)
                    r.create_dataset(k, data=v)
            os.replace(tmp, dst)
            split = int(np.sum(np.unique(uk[:, :3], axis=0, return_counts=True)[1] > 1))
            print(
                f"{dst}: {m} rows from {len(rows['idx'])} L0 rows, {len(ub)} blocks, "
                f"ref_elem {ref} (K {ref_k[ref]:.2f}, floor {ref_info['floor']:.2f}, "
                f"level {ref_info['level']:.3f} above it, {len(ref_info['low'])} inputs low"
                f"{', WEAK' if ref_info['weak'] else ''}), "
                f"{split} (block,slot) pairs split by a prn swap, "
                f"{os.path.getsize(dst) / 1e6:.1f} MB (L0 {os.path.getsize(p) / 1e6:.1f} MB)"
            )


# ---------------------------------------------------------------------------------------------
# verify
# ---------------------------------------------------------------------------------------------
def day_references(h5py, out, n, day):
    """One day's rung files as (path, ref_elem, new_rule, weak, low inputs), and the inputs
    that are low in more than half of the files cut by rung_reference that are not weak:
    dishes without the signal for the whole fleet, not one chain's trouble."""
    files, votes, judged = [], {}, 0
    for p in sorted(glob.glob(os.path.join(out, f"rung{n}", "*", "*", day + ".h5"))):
        try:
            with h5py.File(p, "r", locking=False) as f:
                a = f.attrs
                new = "ref_rule" in a
                weak = bool(a["ref_weak"]) if new else False
                low = [int(e) for e in a["ref_low"]] if new else []
                files.append((p, int(a["ref_elem"]), new, weak, low))
        except (OSError, KeyError) as e:
            print(f"{p}: not read ({e})")
            continue
        if new and not weak:
            judged += 1
            for e in low:
                votes[e] = votes.get(e, 0) + 1
    return files, sorted(e for e, v in votes.items() if 2 * v > judged), judged


def cmd_refcheck(args):
    """Is every cohref of the day against an input that carries the signal?

    Prints 'refcheck DAY: OK ...' or 'refcheck DAY: ATTENTION ...' and exits 1 on ATTENTION,
    so a cron or the rung loop can raise it. ATTENTION is: a file cut by the old rule (no
    ref_rule attr; it chose by power) whose ref_elem is one of the day's low inputs: its
    cohref needs a re-cut; or a set of low inputs that differs from --prev's (a dish lost or
    regained the signal); or nothing to say OK on: no rung file for the day, no file that
    can judge the inputs (none cut by rung_reference that is not weak) and no --low given,
    or most of the day's new files weak. A file cut by rung_reference is never told to
    re-cut: a re-cut would choose the same input, and one weak file is counted, not raised.
    A day with no file that can judge is checked against --low."""
    h5py = h5py_mod()
    files, low, judged = day_references(h5py, args.out, args.n, args.day)
    if not judged:
        low = sorted(args.low)
    refs = {}
    for _, ref, _, _, _ in files:
        refs[ref] = refs.get(ref, 0) + 1
    bad = [p for p, ref, new, _, _ in files if not new and ref in low]
    old = sum(1 for f in files if not f[2])
    weak = sum(1 for f in files if f[3])
    notes = []
    if not files:
        notes.append("no rung file for the day")
    elif not judged and not low:
        notes.append(
            "no file can judge the inputs (give --low, or cut by the new rule)"
        )
    if 2 * weak > max(len(files) - old, 1):
        notes.append(f"{weak} of the {len(files) - old} new-rule files are weak")
    if bad:
        notes.append(
            f"{len(bad)} old-rule files have cohref against a low input (re-cut them)"
        )
    if args.prev:
        _, low_prev, judged_prev = day_references(h5py, args.out, args.n, args.prev)
        if judged and judged_prev and low_prev != low:
            gone = sorted(set(low) - set(low_prev))
            back = sorted(set(low_prev) - set(low))
            notes.append(
                f"low inputs changed since {args.prev}: lost {gone}, back {back}"
            )
    top = sorted(refs.items(), key=lambda x: -x[1])[:5]
    print(
        f"refcheck {args.day}: {'ATTENTION' if notes else 'OK'} rung{args.n}: "
        f"{len(files)} files ({old} cut by the old rule, {weak} weak), "
        f"reference inputs {', '.join(f'{e} ({c})' for e, c in top)}; "
        f"low inputs {'from --low ' if not judged else ''}{low}"
        f"{'; ' + '; '.join(notes) if notes else ''}"
    )
    for p in bad[: args.show]:
        print(f"   {p}")
    if args.json:
        tmp = args.json + ".tmp"
        with open(tmp, "w") as f:
            json.dump(
                dict(
                    day=args.day,
                    rung=args.n,
                    checked=iso(time.time()),
                    ok=not notes,
                    files=len(files),
                    old_rule=old,
                    weak=weak,
                    low=low,
                    bad=bad,
                    notes=notes,
                ),
                f,
            )
        os.replace(tmp, args.json)
    if notes:
        raise SystemExit(1)


def cmd_verify(args):
    h5py = h5py_mod()
    epochs = load_pointings(args.pointings)
    rng = np.random.default_rng(args.seed)
    frames = list(raw.iter_frames(args.raw))
    if not frames:
        raise SystemExit("no frames")
    per_frame_utc0 = [h["utc0"] for h, _ in frames if h.get("utc0")]
    if not per_frame_utc0:
        raise SystemExit("v2 frames carry no utc0")
    n_utc0 = len(set(per_frame_utc0))
    if n_utc0 > 1:
        raise SystemExit(
            f"frames carry {n_utc0} distinct utc0 (re-base inside the file): compact refuses it"
        )
    utc0 = float(per_frame_utc0[-1])
    cells = [
        (fi, p)
        for fi, (h, a) in enumerate(frames)
        for p in np.nonzero(a["n_rec"] > 0)[0]
    ]
    pick = rng.choice(len(cells), size=min(args.n, len(cells)), replace=False)
    bad = 0
    cache = {}
    for c in pick:
        fi, p = cells[c]
        h, a = frames[fi]
        utc = frame_utc(h, utc0)
        path = os.path.join(
            args.l0,
            "l0",
            pointing_at(epochs, utc),
            sender_name(h["chain"]),
            utc_day(utc) + ".h5",
        )
        if path not in cache:
            if not os.path.exists(path):
                print(f"✗ missing {path}")
                bad += 1
                cache[path] = None
                continue
            f = h5py.File(path, "r")
            ridx = f["rows/idx"][:]
            rslot = f["rows/slot"][:]
            cache[path] = (f, ridx, rslot)
        if cache[path] is None:
            bad += 1
            continue
        f, ridx, rslot = cache[path]
        hit = np.nonzero((ridx == h["idx"]) & (rslot == p))[0]
        if len(hit) != 1:
            print(
                f"✗ idx {h['idx']} slot {p}: {len(hit)} row(s) in {os.path.basename(path)}"
            )
            bad += 1
            continue
        r = int(hit[0])
        checks = [
            ("prn", int(f["rows/prn"][r]) == int(a["prn"][p])),
            ("n_rec", int(f["rows/n_rec"][r]) == int(a["n_rec"][p])),
            ("n_reanchor", int(f["rows/n_reanchor"][r]) == int(a["n_reanchor"][p])),
            ("phi0", float(f["rows/phi0"][r]) == float(a["phi0"][p])),
            ("w", np.array_equal(f["rows/w"][r], a["w"][p])),
            ("energy", np.array_equal(f["rows/energy"][r], a["energy"][p])),
            ("incoh", np.array_equal(f["rows/incoh"][r], a["incoh"][p])),
            ("coh_re", np.array_equal(f["rows/coh"][r].real, a["coh_re"][p])),
            ("coh_im", np.array_equal(f["rows/coh"][r].imag, a["coh_im"][p])),
        ]
        wi = np.nonzero(f["win/idx"][:] == h["idx"])[0]
        checks.append(
            (
                "win",
                len(wi) == 1
                and abs(float(f["win/utc"][wi[0]]) - utc) < 1e-6
                and int(f["win/wstart0"][wi[0]]) == h["wstart0"],
            )
        )
        fails = [k for k, ok in checks if not ok]
        if fails:
            print(f"✗ idx {h['idx']} slot {p} prn {a['prn'][p]}: {fails}")
            bad += 1
    for v in cache.values():
        if v:
            v[0].close()
    print(
        f"{'PASS' if not bad else 'FAIL'}: {len(pick) - bad}/{len(pick)} cells bit-identical "
        f"({len(cache)} L0 file(s), {len(frames)} frames in {os.path.basename(args.raw)})"
    )
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("compact", help="raw -> L0 HDF5 per (pointing, sender, day)")
    p.add_argument("--raw", default="/mnt/cs00/data/kvand/gnss_cube/raw")
    p.add_argument("--out", default="/mnt/cs00/data/kvand/gnss_cube")
    p.add_argument(
        "--mtime-tol",
        type=float,
        default=60.0,
        help="max |utc(last window) - file mtime|, in seconds, before the file's "
        "epoch is refused (rawFileWrite closes a file within seconds of its last window)",
    )
    p.add_argument(
        "--include-open",
        action="store_true",
        help="also fold the newest (still open) file; once it grows, later passes skip "
        "it, so its later frames are never folded",
    )
    p.add_argument(
        "--batch",
        type=int,
        default=12,
        help="raw files per HDF5 flush and manifest save",
    )
    p.add_argument(
        "--newest-first",
        action="store_true",
        help="fold the newest raw files first, so a backlog never delays the latest days "
        "(rungs and maps do not depend on the order windows reach L0)",
    )
    p.add_argument(
        "--max-files",
        type=int,
        default=0,
        help="fold at most this many raw files per pass (0: all), so a backlog is worked "
        "through in passes the loop's other steps can run between",
    )
    p.add_argument(
        "--readers",
        type=int,
        default=1,
        help="raw files read and parsed ahead on threads (the raw store is read-bound)",
    )
    p.add_argument(
        "--max-read-mbps",
        type=float,
        default=0.0,
        help="hold the raw reads to this average, in MB/s (0: as fast as the store allows), to "
        "leave room on a link the archive host shares",
    )
    p.add_argument(
        "--redo",
        action="store_true",
        help="fold every raw file under --raw again (all days), refused ones included. An L0 "
        "file takes nothing from a raw file it lists in source_files, so first delete the L0 "
        "(and phase12) of every day those files cover",
    )
    p.add_argument("--pointings", default=DEFAULT_POINTINGS)
    p.add_argument(
        "--phase-model",
        default=None,
        help="an element model JSON (elem_ref's): also write the phase stage's 12-window "
        "steered sums to <out>/phase12 (gnss_cube_phase.py; directions from "
        "gnss_geom_archive.py, env GEOM_PIN). Off without it",
    )
    p.add_argument(
        "--phase-positions",
        default=None,
        help="the by-dish element positions JSON the phase stage steers with",
    )
    p.add_argument(
        "--phase-el-min",
        type=float,
        default=0.0,
        help="the phase stage leaves out windows of satellites below this elevation, deg",
    )
    p.add_argument(
        "--power-spool",
        help="a directory on this host: also keep each window's incoherent sums there for "
        "the power maps (gnss_cube_power.py; gnss_l0_power.py --spool makes the pieces)",
    )
    p.add_argument(
        "--power-spool-skip",
        help="signals the power stage leaves out, comma separated (those of the 10-ms stream)",
    )
    p.set_defaults(fn=cmd_compact)
    p = sub.add_parser("ls", help="completeness of L0 files")
    p.add_argument("paths", nargs="+")
    p.add_argument(
        "--gaps",
        action="store_true",
        help="list every hole with its attribution (default: only the downstream ones)",
    )
    p.add_argument("--rel", help="print paths relative to this dir")
    p.set_defaults(fn=cmd_ls)
    p = sub.add_parser("rung", help="L0 -> exact n-window sums")
    p.add_argument("files", nargs="+")
    p.add_argument("--n", type=int, nargs="+", required=True, choices=(12, 60))
    p.add_argument(
        "--skip-done",
        action="store_true",
        help="skip an L0 file whose rungs all exist and are newer than it",
    )
    p.add_argument(
        "--max-read-mbps",
        type=float,
        default=0.0,
        help="hold the L0 reads to this average, MB/s (0 = unpaced)",
    )
    p.add_argument("--out", default="/mnt/cs00/data/kvand/gnss_cube")
    p.add_argument(
        "--l0-root",
        default="/mnt/cs00/data/kvand/gnss_cube",
        help="root of the input L0 tree: a file's path under <root>/l0/ is kept under "
        "<out>/rung<n>/ ('' = the file name only)",
    )
    p.set_defaults(fn=cmd_rung)
    p = sub.add_parser("refcheck", help="a day's rungs: is cohref against a live input")
    p.add_argument("day", help="YYYYMMDD")
    p.add_argument("--n", type=int, default=12, choices=(12, 60))
    p.add_argument("--out", default="/mnt/cs00/data/kvand/gnss_cube")
    p.add_argument("--prev", help="YYYYMMDD: report a change of the low inputs since")
    p.add_argument(
        "--low",
        type=lambda v: [int(x) for x in v.split(",") if x],
        default=[],
        help="inputs to hold low when the day has no file cut by rung_reference",
    )
    p.add_argument("--show", type=int, default=8, help="list this many bad files")
    p.add_argument("--json", help="also write the result here (for a health check)")
    p.set_defaults(fn=cmd_refcheck)
    p = sub.add_parser("verify", help="raw <-> L0 bit-for-bit round trip")
    p.add_argument("--raw", required=True)
    p.add_argument("--l0", default="/mnt/cs00/data/kvand/gnss_cube")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--pointings", default=DEFAULT_POINTINGS)
    p.set_defaults(fn=cmd_verify)
    args = ap.parse_args()
    # A missing pointings file files every row under l0/unknown/: acceptable when named on purpose
    # (--pointings), never as the silent default.
    if getattr(args, "pointings", None) == DEFAULT_POINTINGS and not os.path.exists(
        DEFAULT_POINTINGS
    ):
        raise SystemExit(
            f"no pointings file at {DEFAULT_POINTINGS}: set GNSS_CUBE_POINTINGS or pass "
            f"--pointings (a missing file named that way files rows under l0/unknown/)"
        )
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
