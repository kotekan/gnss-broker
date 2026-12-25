#!/usr/bin/env python3
"""The daily plot page: the figures of one UTC day, made from the runner's day files (KV 12-25).

    gnss_day_plots.py --day 20261225 --pieces /var/tmp/gnss-reduce/20261225 --out PLOTS.tar

A product of rec_reduce.py of kind "day", the last in its list. It reads the other products' day
files, <pieces>/../days/<name>_<signal>_<day>.h5 (or, when the runner has already deleted one here,
its copy on cs00, whose path is in <pieces>/../days.json), runs the figure scripts in dayplots/
one after the other, writes the page <pages>/<day>/index.html with the figures beside it, renews the
list of days <pages>/index.html, and packs the day's directory into --out, which the runner copies
to cs00 as plots/all_<day>.tar.

WAITING. Exit status 75 (not ready, no try is counted) while a day file is neither there nor given
up by the runner, or the night's projection may still give its figures (its status.json: running,
or not started yet), until --wait-h hours after the day's end. Then the page is made with what there
is: a projection that was refused, failed or died is not waited for. A figure whose files are missing, or whose
script fails, is listed on the page under "Not on this page" with the reason; the page is still
made, and the exit status is 0 when it holds at least one figure.

    --only NAME[,NAME]   these steps only (a test); --keep-work leaves the scratch directory

Scratch (the reduced power files, about 1.5 GB) is under --work and removed at the end. Reads of a
file on this host's disk are not held back; reads from cs00 are paced (--mbps) and made under the
archive lock, at most 240 s at a time (dayplots/cs00.py)."""
import argparse
import calendar
import glob
import json
import os
import shutil
import socket
import subprocess
import sys
import tarfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(HERE, "dayplots")
sys.path.insert(0, SCRIPTS)
import make_html  # noqa: E402

NOT_READY = 75
MAX_TRIES = 3  # rec_reduce.py's: a product with so many failures is given up
PROJ = "/home/kvand/gnss/fixtures/proj_nightly/day"
PROJ_FIGS = (  # figs_night.py's name, the page's name
    ("w_all_%s.png", "projection_waterfall.png"),
    ("s_full_%s.png", "projection_spectrum.png"),
)
# the power maps, one per band. QZSS and SBAS stand still in the sky, so no level can be found for
# them against another satellite: they are left out
BANDS = {
    "1176": ("All systems, 1176.45 MHz", ("gps_l5", "gal_e5a", "bds_b2a")),
    "1202": ("GuoWang, 1202.025 MHz", ("gw_1202",)),
    "1279": (
        "Galileo E6 and BeiDou B3I, 1279 and 1269 MHz",
        ("gal_e6", "bds_b3i"),
    ),
    "1575": (
        "All systems, 1575.42 MHz",
        ("gps_l1ca", "gps_l1c", "gal_e1c", "bds_b1c"),
    ),
    "cs": ("CentiSpace, 1176.45 MHz", ("cs_1176",)),
}
CPLX = {  # the inputs against the array: label, cplx_solve.py's kind, product, signals
    "1202": ("GuoWang 1202 MHz", "stream", "cplx", ("gw_1202",)),
    "1176": ("1176 MHz", "p12", "p12cplx", ("gps_l5", "gal_e5a", "bds_b2a")),
    "1279": ("1279 and 1269 MHz", "p12", "p12cplx", ("gal_e6", "bds_b3i")),
}
CHAINS = "gps_l5 gal_e5a bds_b2a gal_e5b bds_b2b glo_l3oc gal_e6 bds_b3i".split()
CLOCK = "gal_e5a gps_l5 bds_b2a glo_l3oc gw_1202".split()  # the first also at 1 s


def read_json(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def wanted(day):
    """The day files the figures read, by their stem (<name>_<signal>_<day>)."""
    return (
        ["power_%s_%s" % (s, day) for _, ss in BANDS.values() for s in ss]
        + ["%s_%s_%s" % (p, s, day) for _, _, p, ss in CPLX.values() for s in ss]
        + ["abs_%s_%s" % (s, day) for s in ["gw_1202"] + CHAINS]
        + ["phase_gw_1202_%s" % day]
    )


def find(a, stem):
    """(path or None, may it still come?) of a day file."""
    name = stem + ".h5"
    path = os.path.join(a.days_dir, name)
    if os.path.exists(path):
        return path, False
    root = a.done.get(name, {}).get("root")
    if root and os.path.exists(root):
        return root, False
    given_up = read_json(path + ".failed").get("n", 0) >= MAX_TRIES
    return None, not given_up


def alive(status):
    """Is the job that wrote this status still there? Only its own host can tell."""
    if status.get("host") != socket.gethostname():
        return True
    try:
        with open("/proc/%d/cmdline" % status["pid"], "rb") as fh:
            return b"proj_night" in fh.read()
    except (OSError, KeyError):
        return False


def projection(a, now):
    """([(source, name on the page)] of the night's figures that are there, may more still come?,
    why they are not all there). proj_night.py writes status.json when it starts and when it ends.
    """
    d = os.path.join(a.proj, a.day)
    night, status = read_json(d + "/night.json"), read_json(d + "/status.json")
    tag = night.get("tag", "none")
    got = [(os.path.join(d, "figs", s % tag), n) for s, n in PROJ_FIGS]
    got = [g for g in got if os.path.exists(g[0])]
    state = status.get("state", "")
    if len(got) == len(PROJ_FIGS) and state != "running":
        return got, False, ""
    if state == "running":
        if alive(status):
            return got, True, "the night's projection was still running"
        return got, False, "the night's projection died while it ran"
    if state or night:
        why = status.get("why") or "it made no such figure"
        return got, False, "the night's projection, %s: %s" % (state or "done", why)
    # its cron line starts it at 03:30 UTC
    return got, now < a.end + 6 * 3600, "the night's projection did not start"


def steps(a, files, work, new, why):
    """Yields (name, argv, "") or (name, None, why not) in the order they run. A generator: a step is
    put together after the steps before it have run, from what they have left behind (and why, what
    kept them from it). First the
    reductions (work/solve/*.npz), then the figures, whose steps have the figure's name.
    """
    day = a.day
    iso = "%s-%s-%s" % (day[:4], day[4:6], day[6:])
    script = lambda n: [sys.executable, "-B", os.path.join(SCRIPTS, n + ".py")]
    fig = lambda n: os.path.join(new, n + ".png")
    cache, solve = os.path.join(work, "cache"), os.path.join(work, "solve")
    os.makedirs(solve, exist_ok=True)
    at = lambda n: os.path.join(solve, n + ".npz")
    made = lambda n: at(n) if os.path.exists(at(n)) else None
    lost = lambda stems: "no day file " + ", ".join(stems)
    because = lambda *names: "; ".join(why[n] for n in names if n in why)

    for b, (_, ss) in BANDS.items():
        have = []
        for x in ss:
            stem = "power_%s_%s" % (x, day)
            f = "%s:%s" % (files.get(stem), x)
            if not files.get(stem):
                yield "reduce_" + x, None, lost([stem])
                continue
            yield "reduce_" + x, script("band_cache") + [cache, f], ""
            if glob.glob(os.path.join(cache, "*%s_%s*.npz" % (x, day))):
                have.append(f)
        if have:
            yield "power_" + b, script("band_solve") + [cache, at("p" + b)] + have, ""
        else:
            yield "power_" + b, None, because(*["reduce_" + x for x in ss])
    for b, (_, kind, p, ss) in CPLX.items():
        stems = ["%s_%s_%s" % (p, x, day) for x in ss]
        have = ["%s:%s" % (files[t], x) for t, x in zip(stems, ss) if files.get(t)]
        if have:
            yield "cplx_" + b, script("cplx_solve") + [at("c" + b), kind] + have, ""
        else:
            yield "cplx_" + b, None, lost(stems)

    P, C = {b: made("p" + b) for b in BANDS}, {b: made("c" + b) for b in CPLX}
    for b, (label, _) in BANDS.items():
        title = "%s: signal over quiet noise, %s" % (label, iso)
        argv = script("power_maps") + [P[b], fig("maps_" + b), title, iso]
        if (
            b == "cs"
        ):  # few satellites: larger pixels, and the difference to the other systems' map
            argv += ["32"] + ([P["1176"]] if P["1176"] else [])
        yield "maps_" + b, argv if P[b] else None, because("power_" + b)
    have = [P[b] for b in BANDS if P[b] and b != "cs"]
    argv = script("power_health") + [fig("power_health"), iso] + have
    yield "power_health", argv if have else None, because("power_1176")

    gw = files.get("abs_gw_1202_" + day)
    argv = script("abs_gw") + [gw, C["1202"] or "-", fig("abs_gw"), iso]
    yield "abs_gw", argv if gw else None, "" if gw else lost(["abs_gw_1202_" + day])
    # the chain files under the names abs_band.py looks for; the days before come from cs00
    links = os.path.join(work, "abs")
    os.makedirs(links, exist_ok=True)
    chains = [c for c in CHAINS if files.get("abs_%s_%s" % (c, day))]
    for c in chains:
        link = os.path.join(links, "%s_%s.h5" % (c, day))
        if not os.path.lexists(link):
            os.symlink(files["abs_%s_%s" % (c, day)], link)
    band = os.path.join(new, "abs_band.npz")
    argv = script("abs_band") + [os.path.join(work, "band"), day, fig("abs_band"), band]
    argv += [links] + ([os.path.join(a.root, a.pointing, "abs")] if a.root else [])
    reason = lost(["abs_%s_%s" % (c, day) for c in CHAINS])
    yield "abs_band", argv if chains else None, reason
    band = band if os.path.exists(band) else None
    argv = script("phase_health") + [gw or "-", band or "-", fig("phase_health"), iso]
    yield "phase_health", argv if gw or band else None, because("abs_gw", "abs_band")

    have = ["%s=%s" % (CPLX[b][0], C[b]) for b in CPLX if C[b]]
    argv = script("inputs") + [fig("inputs"), iso] + have
    yield "inputs", argv if have else None, because(*["cplx_" + b for b in CPLX])
    have = [
        "%s=%s=%s" % (CPLX[b][0], P[b], C[b]) for b in ("1202", "1176") if P[b] and C[b]
    ]
    argv = script("input_health") + [fig("input_health"), iso] + have
    reason = because("power_1202", "cplx_1202", "power_1176", "cplx_1176")
    yield "input_health", argv if have else None, reason
    argv = script("input_beam") + [P["1202"], fig("input_beam"), iso]
    yield "input_beam", argv if P["1202"] else None, because("power_1202")

    argv = script("clock_rows") + [at("clock"), day, a.obs] + CLOCK
    yield "clock_rows", argv, ""
    phase = files.get("phase_gw_1202_" + day) or "-"
    argv = script("clock_fig") + [made("clock"), phase, fig("clock")]
    yield "clock", argv if made("clock") else None, because("clock_rows")


def bore(files):
    """The pointing "az,el" as the day's power files have it."""
    import h5py

    for stem, path in files.items():
        if path and stem.startswith("power_"):
            with h5py.File(path, "r") as f:
                if "pointing_az" in f.attrs and "pointing_el" in f.attrs:
                    return "%.4f,%.4f" % (
                        float(f.attrs["pointing_az"]),
                        float(f.attrs["pointing_el"]),
                    )
    return ""


def run_steps(a, files, work, new, say):
    """Run the figure scripts. {figure or step: why it is not there}."""
    why = {}
    env = dict(os.environ, MPLCONFIGDIR=os.path.join(work, "mpl"), PYTHONPATH=SCRIPTS)
    env["DAYPLOT_MBPS"] = str(a.mbps)  # for cs00 only, see dayplots/cs00.py
    env["DAYPLOT_FLAGS"] = a.flags
    where = bore(files)
    if where:
        env["DAYPLOT_BORE"] = where
    for name, argv, reason in steps(a, files, work, new, why):
        if a.only and not any(name.startswith(o) for o in a.only.split(",")):
            continue
        if not argv:
            why[name] = reason
            say("%s: %s" % (name, reason))
            continue
        t0 = time.time()
        try:
            p = subprocess.run(
                argv,
                cwd=work,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=a.step_timeout_s,
            )
            text = p.stdout.decode(errors="replace").strip()
            if p.returncode:
                why[name] = (
                    "the script failed: "
                    + (text.splitlines() or ["no message"])[-1][:200]
                )
        except subprocess.TimeoutExpired:
            text, why[name] = "", "the script took more than %.0f min" % (
                a.step_timeout_s / 60
            )
        say(
            "%s: %s [%.0f s]"
            % (
                name,
                why.get(name) or (text.splitlines() or [""])[-1][:200],
                time.time() - t0,
            )
        )
    return why


def publish(a, new):
    """The finished directory takes the day's place on the page; the tar holds the same files."""
    with tarfile.open(a.out, "w") as tar:
        for n in sorted(os.listdir(new)):
            tar.add(os.path.join(new, n), arcname="%s/%s" % (a.day, n))
        tar.add(os.path.join(a.pages, "style.css"), arcname="style.css")
    dst, old = os.path.join(a.pages, a.day), os.path.join(a.pages, "." + a.day + ".old")
    shutil.rmtree(old, ignore_errors=True)
    if os.path.exists(dst):
        os.rename(dst, old)
    os.rename(new, dst)
    shutil.rmtree(old, ignore_errors=True)
    make_html.index(a.pages)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--day", required=True)
    ap.add_argument(
        "--pieces",
        required=True,
        help="the runner's directory of the day; day files are in ../days",
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--pages", default="/var/tmp/gnss-plots")
    ap.add_argument(
        "--work", default="", help="scratch (default <pieces>/../plots-work)"
    )
    ap.add_argument("--proj", default=PROJ)
    ap.add_argument(
        "--obs",
        default="/mnt/gnss-ram/obs/chord",
        help="the trackers' rows (today's and yesterday's are in cx40's RAM)",
    )
    ap.add_argument(
        "--flags",
        default="/var/tmp/gnss-logs/gnss_bad_inputs_relay.log",
        help="the log of the site's bad-input lists",
    )
    ap.add_argument(
        "--root", default="/mnt/cs00/data/kvand/gnss_beam/v1", help="'' for none"
    )
    ap.add_argument(
        "--pointings",
        default=os.path.normpath(os.path.join(HERE, "../../../config/pointings.yaml")),
    )
    ap.add_argument("--mbps", type=float, default=25.0, help="for reads from cs00")
    ap.add_argument("--wait-h", type=float, default=12.0)
    ap.add_argument("--step-timeout-s", type=float, default=3600.0)
    ap.add_argument("--only", default="")
    ap.add_argument("--keep-work", action="store_true")
    a = ap.parse_args(argv)
    say = lambda m: print(time.strftime("%H:%M:%SZ", time.gmtime()), m, flush=True)

    base = os.path.dirname(os.path.abspath(a.pieces))
    a.days_dir, a.done = os.path.join(base, "days"), read_json(
        os.path.join(base, "days.json")
    )
    a.end = end = calendar.timegm(time.strptime(a.day, "%Y%m%d")) + 86400
    files, coming = {}, []
    for stem in wanted(a.day):
        files[stem], later = find(a, stem)
        if later:
            coming.append(stem)
    proj, later, no_proj = projection(a, time.time())
    if later:
        coming.append("the night's projection figures")
    if coming and time.time() < end + a.wait_h * 3600:
        say("%s: waits for %d: %s" % (a.day, len(coming), ", ".join(coming[:6])))
        return NOT_READY
    try:
        sys.path.insert(0, HERE)
        import gnss_cube_compact

        a.pointing = gnss_cube_compact.pointing_at(
            gnss_cube_compact.load_pointings(a.pointings), end - 1
        )
    except ImportError:
        a.pointing = "unknown"

    work = a.work or os.path.join(base, "plots-work")
    os.makedirs(os.path.join(work, "cache"), exist_ok=True)
    new = os.path.join(a.pages, "." + a.day + ".new")
    shutil.rmtree(new, ignore_errors=True)
    os.makedirs(new)
    try:
        why = run_steps(a, files, work, new, say)
        for src, name in proj:
            shutil.copy(src, os.path.join(new, name))
        for _, name in PROJ_FIGS:
            why.setdefault(name[:-4], no_proj)
        if not glob.glob(os.path.join(new, "*.png")):
            say("%s: no figure could be made" % a.day)
            return 1
        make_html.day_page(a.pages, new, a.day, a.pointing, why)
        publish(a, new)
    finally:
        shutil.rmtree(new, ignore_errors=True)
        if not a.keep_work:
            shutil.rmtree(work, ignore_errors=True)
    n = len(glob.glob(os.path.join(a.pages, a.day, "*.png")))
    say(
        "%s: page with %d figures, %d steps without one; %s, %.1f MB"
        % (a.day, n, sum(map(bool, why.values())), a.out, os.path.getsize(a.out) / 1e6)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
