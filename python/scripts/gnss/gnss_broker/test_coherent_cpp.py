"""fleet_coherent's answer taken from the telemetry gather (--coherent-cpp).

    python3 -m gnss_broker.test_coherent_cpp     (from python/scripts/gnss)

The C++ is not needed: the canned replies are fleet_coherent's own output, over frames held by a
real TelemClient, written as the gather writes it (GET <fleet-trim-url>/get_coherent). What is
pinned here is everything between the wire and the chain's cycle:

  Reply     a valid reply becomes fleet_coherent's dict exactly; any other raises.
  Fallback  whatever raises, the same cycle runs the Python path; no reply, however mangled,
            reaches a consumer that could raise on it. The cycle loop has no catch, so one that
            did would stop the chain until the next broker restart.
  Mode      the flag, the mode file, and nothing at all under a transcript.
  Check     the COH-CPP line: same windows, same seed, or a reason why not; its schedule.
  Line      FLEET-COH's trailing source, and the rows before it unchanged.

Agreement of the C++ with the Python on identical bytes is scripts/gnss/fleetdll_gate.py's.

@author Keith Vanderlinde
"""

import cmath
import copy
import http.server
import io
import json
import math
import os
import random
import re
import struct
import sys
import tempfile
import threading
import time
import types
import unittest
import urllib.error
import urllib.parse
from unittest import mock

from gnss_broker import cli, fleet, fleetdll, instruments, publish, telem, transport
from gnss_broker.context import ChainContext

CHAIN = "gal_e5a"
URL = "http://127.0.0.1:9/fleet_trim"
HOP_RATE = 195312.5
N_WIN = 32
MIN_INST, MIN_REC = 3, 32
N_REC, HOPS_PER_REC, FFT = 4, 2048, 16384
# String order differs from numeric order; 30 is noise alone.
PRNS = (7, 10, 21, 30)
INSTS = ("cx19.0", "cx19.1", "cx27.0", "cx27.1", "cx42.0")
LATE = "cx43.0"  # holds only the newest windows: too few hops, so it is dropped
NOW = 1766371200.25


def frame(inst, win, cells, chain=CHAIN):
    """One wire frame; cells[r][k] = (P_re, P_im, P_energy) of PRNS[k]."""
    row_total = telem._ROW_FLOATS + telem._CHAN_FLOATS
    hdr = telem._HDR.pack(
        telem._MAGIC,
        telem._VERSION,
        N_REC,
        len(PRNS),
        telem._ROW_FLOATS,
        1,
        32,
        HOPS_PER_REC,
        FFT,
        win,
        win,
        win * N_REC * HOPS_PER_REC * FFT,
        0.0,
        (1 << N_REC) - 1,
        1,
        row_total,
        chain.encode(),
        inst.encode(),
        *([5972] + [0] * (telem._MAX_CHAN - 1)),
    )
    body = [0.0] * (N_REC * len(PRNS) * row_total)
    for r in range(N_REC):
        for k, prn in enumerate(PRNS):
            b = (r * len(PRNS) + k) * row_total
            body[b + telem.REC_PRN] = float(prn)
            re_, im_, en = cells[r][k]
            body[b + telem.REC_P_RE] = re_
            body[b + telem.REC_P_IM] = im_
            body[b + telem.REC_P_ENERGY] = en
    return hdr + struct.pack("<%df" % len(body), *body)


def gathered(first=1000, n=36):
    """A TelemClient holding n windows of INSTS (and LATE's few): a common phase per record, a
    rate ramp and a constant offset per instance on every PRN but 30."""
    rng = random.Random(3)
    c = telem.TelemClient(depth=64)
    off = {u: rng.uniform(-3.0, 3.0) for u in INSTS + (LATE,)}
    for w in range(first, first + n):
        sky = [[rng.uniform(-3.0, 3.0) for _ in PRNS] for _ in range(N_REC)]
        for u in INSTS + ((LATE,) if w >= first + n - 5 else ()):
            cells = []
            for r in range(N_REC):
                t = (w * N_REC + r) * HOPS_PER_REC / HOP_RATE
                row = []
                for k, prn in enumerate(PRNS):
                    en = 50.0 + 5.0 * k
                    amp = 0.0 if prn == 30 else 1.0
                    a = amp * cmath.exp(
                        1j * (0.3 * sky[r][k] + off[u] + 2 * math.pi * 1.7 * t)
                    ) + 0.2 * complex(rng.gauss(0, 1), rng.gauss(0, 1))
                    row.append((a.real * en, a.imag * en, en))
                cells.append(row)
            raw = frame(u, w, cells)
            c._store_frame(telem.TelemFrame(telem._HDR.unpack_from(raw, 0), raw, NOW))
    return c


CLIENT = gathered()
ALL_WINS = CLIENT.windows(CHAIN, lag=1)
WINS = ALL_WINS[-N_WIN:]


def python_answer(seed=int(NOW), wins=None, prns=PRNS, client=CLIENT):
    return fleet.fleet_coherent(
        (),
        MIN_INST,
        MIN_REC,
        prns=set(prns),
        floor_margin=3.0,
        seed=seed,
        hop_rate_hz=HOP_RATE,
        source=client.coherent_source(CHAIN, prns=prns, wins=wins or WINS),
    )


PY = python_answer()


def reply(ans=None, wins=None, chain=CHAIN, n_win=N_WIN):
    """The gather's reply holding `ans`, as its JSON reads back: nlohmann's objects are in
    string order, and a tuple is an array."""
    ans, wins = PY if ans is None else ans, wins or WINS
    d = {
        "chain": chain,
        "n_win": n_win,
        "lag": 1,
        "win_lo": wins[0],
        "win_hi": wins[-1],
        "fleet_now": 21584009216,
        "insts": list(INSTS),
        "compute_ms": 3.1,
        "prns": {str(p): v for p, v in ans.items()},
    }
    return json.loads(json.dumps(d, sort_keys=True))


def query(url):
    u = urllib.parse.urlsplit(url)
    return u.path, dict(urllib.parse.parse_qsl(u.query, strict_parsing=True))


def ask(get, **kw):
    """coherent_from_rest as the stage calls it, on `get`."""
    kw = dict(
        dict(
            prns=set(PRNS),
            floor_margin=3.0,
            seed=int(NOW),
            hop_rate_hz=HOP_RATE,
            n_win=N_WIN,
        ),
        **kw,
    )
    return fleet.coherent_from_rest(get, URL, CHAIN, MIN_INST, MIN_REC, **kw)


def types_of(v):
    """v with every leaf replaced by its type. fleet_coherent leaves a numpy.float64 in
    rate_sigma_hz, which is a float to every consumer; the reply's is a plain one."""
    if isinstance(v, dict):
        return {k: types_of(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return type(v)(types_of(x) for x in v)
    return float if isinstance(v, float) else type(v)


def new_ctx(mode=2, mode_file="", client=CLIENT, chain=CHAIN, **args):
    a = dict(
        coherent_cpp=mode,
        coherent_cpp_mode_file=mode_file,
        coherent_cpp_check_s=60.0,
        transcript_read=None,
        transcript_write=None,
        telem_coherent=True,
        telem_windows=N_WIN,
        fleet_trim_url=URL,
        coh_min_instances=MIN_INST,
        coh_min_records=MIN_REC,
        coh_floor_margin=3.0,
        hops_per_sec=HOP_RATE,
        signal=chain,
    )
    a.update(args)
    return ChainContext(
        args=types.SimpleNamespace(**a),
        telem_client=client,
        telem_chain=chain,
        dll_combiners=[],
        seeds={p: {} for p in PRNS},
        dllp=types.SimpleNamespace(fcoh={}, fcoh_n2={}),
        kcoh_rates={},
        t0=NOW,
    )


class Harness(unittest.TestCase):
    """The stage's functions with the clock, the log and the gather's GET replaced."""

    def setUp(self):
        self.now, self.logs, self.urls, self.gets = NOW, [], [], None
        for mod in (fleetdll, transport):
            self._patch(mod, "_now", lambda: self.now)
        for mod in (fleetdll, transport, instruments):
            self._patch(mod, "_log", self.logs.append)
        self._patch(fleetdll, "_get", self._get)
        transport._log_rl_last.clear()
        self.addCleanup(transport._log_rl_last.clear)

    def _patch(self, mod, name, new):
        p = mock.patch.object(mod, name, new)
        p.start()
        self.addCleanup(p.stop)

    def _get(self, url, timeout=5.0):
        self.urls.append(url)
        g = self.gets
        if isinstance(g, BaseException):
            raise g
        return g(url) if callable(g) else copy.deepcopy(g)

    def logged(self, prefix):
        return [m for m in self.logs if m.startswith(prefix)]


# -- the reply -----------------------------------------------------------------------------


class TestReply(unittest.TestCase):
    def test_the_fixture_exercises_the_shape(self):
        """Present and absent PRNs, a dropped instance and a rate, or the rest proves little."""
        self.assertEqual(list(PY), sorted(PRNS))
        self.assertEqual([v["present"] for v in PY.values()], [True, True, True, False])
        self.assertTrue(any(v["dropped"] for v in PY.values()))
        self.assertTrue(all(v["rate_hz"] is not None for v in PY.values()))

    def test_a_valid_reply_is_fleet_coherents_answer(self):
        out, wins = ask(lambda url, timeout: reply())
        self.assertEqual(out, PY)
        self.assertEqual(types_of(out), types_of(PY))
        self.assertEqual(list(out), list(PY), "PRN order")
        self.assertEqual(wins, (WINS[0], WINS[-1]))
        for p in out:
            self.assertEqual(list(out[p]), list(PY[p]), "key order")
            self.assertEqual(list(out[p]["per_inst"]), list(PY[p]["per_inst"]))

    def test_a_rate_the_fit_declined_stays_none(self):
        r = reply()
        r["prns"]["7"].update(rate_hz=None, rate_sigma_hz=None)
        row = ask(lambda url, timeout: r)[0][7]
        self.assertIsNone(row["rate_hz"])
        self.assertIsNone(row["rate_sigma_hz"])

    def test_whole_numbers_and_extra_keys(self):
        """A double the serializer writes without a point is still a float here, and a key a
        newer gather adds does not reach the chain."""
        r = reply()
        r["prns"]["7"].update(deep_snr=1805, new_key=[1])
        r["another"] = 2
        row = ask(lambda url, timeout: r)[0][7]
        self.assertEqual(row["deep_snr"], 1805.0)
        self.assertIs(type(row["deep_snr"]), float)
        self.assertEqual(set(row), set(PY[7]))

    def test_windows_in_which_no_prn_qualified_are_an_answer(self):
        self.assertEqual(ask(lambda url, timeout: reply({})), ({}, (WINS[0], WINS[-1])))

    def test_the_request(self):
        seen = []

        def get(url, timeout):
            seen.append(url)
            return reply()

        ask(get)
        path, q = query(seen[0])
        self.assertEqual(path, "/fleet_trim/get_coherent")
        self.assertEqual(
            q,
            {
                "chain": CHAIN,
                "n_win": "32",
                "lag": "1",
                "min_inst": "3",
                "min_rec": "32",
                "floor_margin": "3.0",
                "seed": str(int(NOW)),
                "hop_rate_hz": "195312.5",
                "prns": "7,10,21,30",
            },
        )
        self.assertIn("prns=7,10,21,30", seen[0], "commas go unescaped")
        x = 0.1 + 0.2
        ask(
            get,
            prns=None,
            hop_rate_hz=x,
            exclude=["cx43", "cx51"],
            win_hi=WINS[-1],
            seed=5,
        )
        _, q = query(seen[1])
        self.assertNotIn("prns", q, "no prns asks for every PRN")
        self.assertEqual(float(q["hop_rate_hz"]), x, "the same double reads back")
        self.assertEqual((q["exclude"], q["win_hi"]), ("cx43,cx51", str(WINS[-1])))

    def test_fenced_nodes_are_the_fences(self):
        """The nodes excluded at the request are those whose frames the fence drops here."""
        fence = {("cx43:12048", None), ("cx51:12048", CHAIN), ("cx52:12048", "gps_l5")}
        with mock.patch.object(transport, "_iface_fence", frozenset(fence)):
            self.assertEqual(fleet.fenced_nodes(CHAIN), ["cx43", "cx51"])
            for n in ("cx43", "cx51", "cx52", "cx19"):
                self.assertEqual(
                    transport.iface_fenced_sender(n + ".1", CHAIN),
                    n in fleet.fenced_nodes(CHAIN),
                )
        self.assertEqual(fleet.fenced_nodes(CHAIN), [])


# One edit of a valid reply: a top-level key set or removed, then the same in PRN 10's row.


def _top(k, v):
    return lambda r: (r.__setitem__(k, v), r)[1]


def _drop_top(k):
    return lambda r: (r.pop(k), r)[1]


def _row(k, v):
    return lambda r: (r["prns"]["10"].__setitem__(k, v), r)[1]


def _drop_row(k):
    return lambda r: (r["prns"]["10"].pop(k), r)[1]


def _inst(u, v):
    return lambda r: (r["prns"]["10"]["per_inst"].__setitem__(u, v), r)[1]


def _prn(k):
    return lambda r: (r["prns"].__setitem__(k, r["prns"].pop("10")), r)[1]


FLOATS = ("deep_snr", "deep_amplitude", "coh_frac", "align", "best_inst_snr", "floor")
NAN, INF = float("nan"), float("inf")


def bad_replies():
    """{what: (a reply that is not the answer)}, each one change away from a valid one."""
    out = {}
    for k in PY[10]:
        out["no %s" % k] = _drop_row(k)
    for k in FLOATS + ("rate_hz", "rate_sigma_hz"):
        for v in (NAN, INF, "1.0", True, [1.0], {}, 10**400):
            out["%s %.12r" % (k, v)] = _row(k, v)
    for k in FLOATS + ("n_src", "n_rec", "present", "per_inst", "dropped"):
        out["%s null" % k] = _row(k, None)
    for k in ("n_src", "n_rec"):
        for v in (5.0, "5", True, -1, 99 if k == "n_src" else -7):
            out["%s %r" % (k, v)] = _row(k, v)
    for v in (1, 0, "true", 1.0):
        out["present %r" % v] = _row("present", v)
    for v in ([], [["cx19.0", 1.0]], "x"):
        out["per_inst %r" % v] = _row("per_inst", v)
    for v in (None, NAN, "3", True):
        out["per_inst value %r" % v] = _inst("cx19.0", v)
    for u in ("", "cx19\n0", "cx\u00e9.0", "\ud800"):
        out["per_inst tag %r" % u] = _row(
            "per_inst", dict(PY[10]["per_inst"], **{u: 1.0})
        )
    for v in (
        {},
        ["cx43.0"],
        [["cx43.0"]],
        [["cx43.0", 1.5]],
        [["cx43.0", None]],
        [["cx43.0", True]],
        [[7, 12]],
        [["cx43.0", 12, 3]],
        [None],
    ):
        out["dropped %r" % (v,)] = _row("dropped", v)
    for k in ("x", "010", "-10", "+10", "10.0", "", "\u0661\u0660", "11"):
        out["PRN key %r" % k] = _prn(k)
    for v in (None, [], 3, "row"):
        out["row %r" % (v,)] = lambda r, v=v: (r["prns"].__setitem__("10", v), r)[1]
    for k in reply():
        out["no top %s" % k] = _drop_top(k)
        out["top %s null" % k] = _top(k, None)
    for v in (31, 33, "32", 32.0, True):
        out["n_win %r" % v] = _top("n_win", v)
    out["another chain"] = _top("chain", "gal_e5b")
    out["win_lo a float"] = _top("win_lo", float(WINS[0]))
    out["windows reversed"] = _top("win_lo", WINS[-1] + 1)
    out["prns a list"] = _top("prns", [])
    out["insts of numbers"] = _top("insts", [1])
    out["unknown chain"] = lambda r: {"chain": CHAIN, "n_win": N_WIN, "prns": {}}
    for v in (None, [], "ok", 3, True, {}):
        out["reply %r" % (v,)] = lambda r, v=v: v
    return out


def failures():
    """Exceptions the GET itself raises."""
    return {
        "HTTP 404": urllib.error.HTTPError(URL, 404, "Not Found", {}, io.BytesIO()),
        "HTTP 500": urllib.error.HTTPError(URL, 500, "Error", {}, io.BytesIO()),
        "timeout": TimeoutError("timed out"),
        "refused": ConnectionRefusedError(111, "Connection refused"),
        "reset": ConnectionResetError(104, "Connection reset by peer"),
        "unreachable": urllib.error.URLError("no route"),
        "fenced": transport.IfaceRefused("fenced"),
        "not JSON": json.JSONDecodeError("Expecting value", "<html>", 0),
        "nested too deep": RecursionError("maximum recursion depth exceeded"),
    }


class TestRefusals(Harness):
    def test_each_bad_reply_raises_and_falls_back_in_the_same_cycle(self):
        cases = bad_replies()
        self.assertGreater(len(cases), 120)
        for what, spoil in cases.items():
            with self.subTest(what):
                bad = spoil(reply())
                with self.assertRaises(Exception):
                    ask(lambda url, timeout: copy.deepcopy(bad))
                self._falls_back(bad)

    def test_each_failed_get_falls_back_in_the_same_cycle(self):
        for what, e in failures().items():
            with self.subTest(what):
                self._falls_back(e)

    def _falls_back(self, gets):
        ctx = new_ctx()
        self.gets, self.logs[:], self.urls[:] = gets, [], []
        transport._log_rl_last.clear()
        # The stand-in for the Python fold: what it returns is what must be served.
        with mock.patch.object(fleetdll, "fleet_coherent", return_value=PY) as fc:
            fleetdll.coherent_combine(ctx)
        self.assertEqual(len(self.urls), 1)
        self.assertEqual(fc.call_count, 1)
        self.assertIs(ctx.dllp.fcoh, PY)
        self.assertEqual(ctx.coh_cpp["src"], "py")
        lines = self.logged("COH-CPP: fallback (")
        self.assertEqual(len(lines), 1, self.logs)
        self.assertNotIn("fallback ()", lines[0], "the line says why")

    def test_the_fallback_is_the_python_answer(self):
        """Without a stand-in: the served dict is the one --coherent-cpp 0 serves."""
        off, arm = new_ctx(0), new_ctx(2)
        fleetdll.coherent_combine(off)
        self.gets = failures()["timeout"]
        fleetdll.coherent_combine(arm)
        self.assertEqual(off.dllp.fcoh, PY)
        self.assertEqual(arm.dllp.fcoh, PY)

    def test_the_fallback_line_is_rate_limited(self):
        self.gets = failures()["HTTP 404"]
        ctx = new_ctx()
        with mock.patch.object(fleetdll, "fleet_coherent", return_value=PY):
            for _ in range(20):  # 40 s of 2 s cycles
                fleetdll.coherent_combine(ctx)
                self.now += 2.0
        self.assertEqual(len(self.urls), 20, "each cycle asks again")
        self.assertEqual(len(self.logged("COH-CPP: fallback")), 2)

    def test_a_good_reply_after_a_bad_one_is_served(self):
        ctx = new_ctx()
        self.gets = failures()["refused"]
        fleetdll.coherent_combine(ctx)
        self.gets = reply()
        with mock.patch.object(fleetdll, "fleet_coherent") as fc:
            fleetdll.coherent_combine(ctx)
        fc.assert_not_called()
        self.assertEqual(ctx.dllp.fcoh, PY)
        self.assertEqual(ctx.coh_cpp["src"], "cpp")


class TestNoReplyReachesAConsumerThatRaises(Harness):
    """Random damage to a reply, run through every consumer of ctx.dllp.fcoh in the cycle."""

    JUNK = (
        None,
        True,
        False,
        0,
        -1,
        7,
        10**30,
        10**400,
        0.0,
        -0.0,
        5e-324,
        1.7e308,
        -1.7e308,
        NAN,
        INF,
        "",
        "7",
        "cx19.0",
        "\ud800",
        [],
        [[]],
        ["cx19.0", 3],
        {},
        {"cx19.0": None},
    )

    def _damage(self, rng, d):
        """One to three random edits anywhere in d: a value replaced, a key removed or added."""
        for _ in range(rng.randint(1, 3)):
            node, path = d, []
            while isinstance(node, (dict, list)) and len(node):
                keys = list(node) if isinstance(node, dict) else range(len(node))
                path.append((node, rng.choice(keys)))
                node = path[-1][0][path[-1][1]]
                if rng.random() < 0.25:
                    break
            if not path:
                return
            at, k = path[-1]
            roll = rng.random()
            if roll < 0.7:
                at[k] = copy.deepcopy(rng.choice(self.JUNK))
            elif roll < 0.9:
                del at[k]
            elif isinstance(at, dict):
                at[str(rng.choice(self.JUNK))[:30]] = copy.deepcopy(
                    rng.choice(self.JUNK)
                )

    @staticmethod
    def _consume(ctx, view):
        """Everything stage_fleet_dll does with fcoh after the combine, in its order."""
        instruments.instr_coherent_rows(ctx)
        for p, v in (ctx.dllp.fcoh or {}).items():
            if v.get("rate_hz") is not None:
                ctx.kcoh_rates[p] = float(v["rate_hz"])
        instruments.instr_dark_inst(ctx)
        row = dict(p_med=1.0, p_pow=4.0, disc=0.0, q=3.0, q_floor=2.0, n_src=5, hop=1)
        view.update(
            {p: dict(row, present=True) for p in PRNS}, {}, {}, [], ctx.dllp.fcoh
        )

    def test_random_damage(self):
        rng = random.Random(20261222)
        pub = publish.FleetPublisher(0, lambda m: None)
        view = pub.register(CHAIN, {})
        view.set_rf(
            {
                "http://%s:12048/gnss%s_srch_tap"
                % tuple(u.split(".")): {
                    "state": "on",
                    "lobes": [{"power": 1.0, "n_chan": 7}],
                }
                for u in INSTS
            },
            NOW,
        )
        served = {"cpp": 0, "py": 0}
        with mock.patch.object(fleetdll, "fleet_coherent", return_value=PY):
            for i in range(2500):
                self.gets = reply()
                self._damage(rng, self.gets)
                ctx = new_ctx()
                ctx.publisher = view
                try:
                    fleetdll.coherent_combine(ctx)
                    self._consume(ctx, view)
                    fleet.coherent_diff(ctx.dllp.fcoh, PY)
                    fleet.coherent_diff(PY, ctx.dllp.fcoh)
                except Exception as e:
                    self.fail("reply %d: %r from %.2000r" % (i, e, self.gets))
                served[ctx.coh_cpp["src"]] += 1
        # Damage that leaves a well-formed answer (a finite float for another, an extra key)
        # is served, and the consumers above took it.
        self.assertGreater(served["cpp"], 125)
        self.assertGreater(served["py"], 1250)


class TestOverHttp(unittest.TestCase):
    """Through transport._get and a real socket: the request arrives whole, and each way the
    server can fail is an exception within the timeout."""

    @classmethod
    def setUpClass(cls):
        cls.seen, cls.mode = [], "ok"

        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(h):
                cls.seen.append(h.path)
                if cls.mode == "hang":
                    time.sleep(1.5)
                body = (
                    {
                        "ok": json.dumps(reply()),
                        "nan": json.dumps(reply()).replace(
                            '"n_rec": 128', '"n_rec": NaN', 1
                        ),
                    }
                    .get(cls.mode, "<html>")
                    .encode()
                )
                try:
                    h.send_response(404 if cls.mode == "404" else 200)
                    h.send_header("Content-Length", str(len(body)))
                    h.end_headers()
                    h.wfile.write(body)
                except OSError:
                    pass  # the client gave up

            def log_message(h, *a):
                pass

        cls.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        cls.srv.daemon_threads = True
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.url = "http://127.0.0.1:%d/fleet_trim/" % cls.srv.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def _ask(self, mode, **kw):
        type(self).mode = mode
        return fleet.coherent_from_rest(
            transport._get,
            self.url,
            CHAIN,
            MIN_INST,
            MIN_REC,
            prns=set(PRNS),
            seed=1,
            hop_rate_hz=HOP_RATE,
            n_win=N_WIN,
            **kw,
        )

    def test_the_wire(self):
        self.assertEqual(self._ask("ok")[0], PY, "17-digit doubles read back exactly")
        path, q = query(self.seen[-1])
        self.assertEqual(path, "/fleet_trim/get_coherent")
        self.assertEqual(q["prns"], "7,10,21,30")
        with self.assertRaises(urllib.error.HTTPError):
            self._ask("404")
        with self.assertRaises(ValueError):
            self._ask("html")
        with self.assertRaises(ValueError):
            self._ask("nan")
        t = time.monotonic()
        with self.assertRaises(TimeoutError):
            self._ask("hang", timeout=0.3)
        self.assertLess(time.monotonic() - t, 1.2)
        self.assertEqual(self._ask("ok")[0], PY, "the next request is a new connection")


# -- the mode ------------------------------------------------------------------------------


class TestModeWords(unittest.TestCase):
    def test_words(self):
        P = cli.parse_coherent_mode
        self.assertEqual(
            [P(w, CHAIN) for w in ("off", "shadow", "arm\n", " ARM ")], [0, 1, 2, 2]
        )
        text = "arm gal_e5a=shadow\ngal_e5b=off  gw_1202=ARM\n"
        self.assertEqual(
            [P(text, c) for c in ("gal_e5a", "gal_e5b", "gw_1202", "gps_l5")],
            [1, 0, 2, 2],
        )

    def test_malformed_for_every_chain(self):
        for text in (
            "",
            " \n",
            "2",
            "armed",
            "gal_e5a=arm",
            "arm shadow",
            "arm gal_e5a",
            "arm gal_e5a=",
            "arm =off",
            "arm gal_e5a=on",
            "arm gal_e5a=off=arm",
            "arm gal_e5a=off gal_e5a=arm",
            "arm, gal_e5a=off",
            "\x00\x01",
        ):
            for chain in (CHAIN, "gps_l5"):
                with self.subTest(text=text, chain=chain):
                    with self.assertRaises(ValueError):
                        cli.parse_coherent_mode(text, chain)


class TestMode(Harness):
    def setUp(self):
        super().setUp()
        d = tempfile.TemporaryDirectory(prefix="coh_mode_")
        self.addCleanup(d.cleanup)
        self.path = os.path.join(d.name, "mode")

    def write(self, text, mode="w"):
        with open(self.path, mode) as fh:
            fh.write(text)

    def test_the_file_overrides_the_flag_without_a_restart(self):
        ctx = new_ctx(0, self.path)
        other = new_ctx(0, self.path, chain="gps_l5")
        got = []
        for text in ("off", "shadow", "arm gal_e5a=shadow", "arm", "arm", "off", "off"):
            self.write(text)
            got.append(
                (fleetdll.coherent_cpp_mode(ctx), fleetdll.coherent_cpp_mode(other))
            )
            self.now += 2.0
        self.assertEqual(got, [(0, 0), (1, 1), (1, 2), (2, 2), (2, 2), (0, 0), (0, 0)])
        self.assertEqual(
            self.logs,
            [
                "COH-CPP: mode %s (from %s), was %s" % (a, self.path, b)
                for a, b in (
                    ("shadow", "off"),  # both chains
                    ("shadow", "off"),
                    ("arm", "shadow"),  # gps_l5
                    ("arm", "shadow"),  # gal_e5a
                    ("off", "arm"),
                    ("off", "arm"),
                )
            ],
        )

    def test_a_file_that_is_no_mode_leaves_the_flags(self):
        for flag in (0, 1, 2):
            for what in ("missing", "empty", "malformed", "binary", "a directory"):
                with self.subTest(flag=flag, what=what):
                    path = self.path
                    if what == "missing":
                        path += ".absent"
                    elif what == "a directory":
                        path = os.path.dirname(path)
                    elif what == "binary":
                        self.write(b"arm \xff\xfe", "wb")
                    else:
                        self.write({"empty": "", "malformed": "arm x"}[what])
                    self.logs[:] = []
                    transport._log_rl_last.clear()
                    ctx = new_ctx(flag, path)
                    for _ in range(100):
                        self.assertEqual(fleetdll.coherent_cpp_mode(ctx), flag)
                        self.now += 2.0
                    lines = self.logged("COH-CPP: mode file %s: " % path)
                    self.assertEqual(len(lines), 1, "one line in 200 s")
                    self.assertTrue(
                        lines[0].endswith(
                            "; --coherent-cpp %d (%s) holds"
                            % (flag, ("off", "shadow", "arm")[flag])
                        ),
                        lines[0],
                    )
                    self.assertEqual(len(self.logs), 1 + (flag > 0), self.logs)

    def test_off_is_todays_path(self):
        """No GET, no file, no line, no suffix: the Python answer alone."""
        ctx = new_ctx(0)
        with mock.patch("builtins.open", side_effect=AssertionError("opened a file")):
            fleetdll.coherent_combine(ctx)
            fleetdll.coherent_cpp_check(ctx)
        self.assertEqual(ctx.dllp.fcoh, PY)
        self.assertEqual((self.urls, self.logs), ([], []))
        self.assertEqual(
            ctx.coh_cpp, {"mode": 0, "src": None, "phase": None, "slot": None}
        )

    def test_nothing_under_a_transcript(self):
        """Replay or recording, whatever the flag and the file say: a replay has no gather, and
        a recording's GETs would be a divergence in its own replay."""
        self.write("arm")
        for kw in ({"transcript_read": "t"}, {"transcript_write": "t"}):
            for flag in (1, 2):
                with self.subTest(flag=flag, **kw):
                    ctx = new_ctx(flag, self.path, **kw)
                    with mock.patch(
                        "builtins.open", side_effect=AssertionError("opened a file")
                    ):
                        for _ in range(70):
                            fleetdll.coherent_cpp_mode(ctx)
                            fleetdll.coherent_cpp_check(ctx)
                            self.now += 2.0
                        self.now = NOW  # PY's seed
                        fleetdll.coherent_combine(ctx)
                    self.assertEqual(ctx.dllp.fcoh, PY)
                    self.assertEqual((self.urls, self.logs), ([], []))

    def test_shadow_serves_python_and_asks_nothing_extra(self):
        ctx = new_ctx(1)
        self.gets = AssertionError("asked")
        fleetdll.coherent_combine(ctx)
        self.assertEqual(ctx.dllp.fcoh, PY)
        self.assertEqual((self.urls, ctx.coh_cpp["src"]), ([], "py"))


class TestFlags(unittest.TestCase):
    NEEDS = [
        "--telem-gather",
        "127.0.0.1:1",
        "--telem-coherent",
        "--fleet-trim-url",
        URL,
    ]

    def _args(self, *argv):
        return cli.build_parser("test").parse_args(["--trackers", "t"] + list(argv))

    def test_defaults(self):
        a = self._args()
        self.assertEqual((a.coherent_cpp, a.coherent_cpp_mode_file), (0, ""))
        cli.check_coherent_cpp(a)
        self.assertEqual(cli._FROZEN["coherent_cpp_check_s"], 60.0)

    def test_the_modes(self):
        for v in "012":
            a = self._args("--coherent-cpp", v, *self.NEEDS)
            self.assertEqual(a.coherent_cpp, int(v))
            cli.check_coherent_cpp(a)
        for v in ("3", "-1", "arm"):
            with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
                self._args("--coherent-cpp", v)

    def test_what_it_needs(self):
        on = (["--coherent-cpp", "1"], ["--coherent-cpp", "2"])
        for argv in on + (["--coherent-cpp-mode-file", "/x"],):
            for drop, name in (
                (slice(0, 2), "--telem-gather"),
                (slice(2, 3), "--telem-coherent"),
                (slice(3, 5), "--fleet-trim-url"),
            ):
                rest = list(self.NEEDS)
                del rest[drop]
                with self.assertRaises(SystemExit) as cm:
                    cli.check_coherent_cpp(self._args(*(argv + rest)))
                self.assertEqual(str(cm.exception), "--coherent-cpp needs %s" % name)
            cli.check_coherent_cpp(self._args(*(argv + self.NEEDS)))

    def test_the_broker_refuses_to_start_without_them(self):
        import gps_distributed_broker as broker

        with self.assertRaises(SystemExit) as cm:
            broker.main(["--trackers", "t", "--coherent-cpp", "2"])
        self.assertIn("--coherent-cpp needs --telem-gather", str(cm.exception))


# -- the check -----------------------------------------------------------------------------


class TestDiff(unittest.TestCase):
    def test_equal_answers(self):
        self.assertEqual(
            fleet.coherent_diff(ask(lambda url, timeout: reply())[0], PY),
            "4 PRNs both | only-cpp - only-py - | n_src diff 0 | max |d snr|/snr 0 | "
            "present flips 0 | max |d rate|/sigma 0, max |d rate| 0 Hz | "
            "floor ratio 1.000000",
        )

    def test_each_difference_is_named(self):
        row = dict(
            deep_snr=100.0,
            n_src=5,
            present=True,
            rate_hz=1.0,
            rate_sigma_hz=0.5,
            floor=4.0,
        )
        py = {p: dict(row) for p in (3, 7, 10, 12)}
        cpp = {p: dict(row, floor=5.0) for p in (7, 10, 12, 21, 30)}
        cpp[7].update(deep_snr=90.0, n_src=4)
        cpp[10].update(present=False, rate_hz=0.75, rate_sigma_hz=100.0)
        cpp[12].update(rate_hz=None)
        self.assertEqual(
            fleet.coherent_diff(cpp, py),
            "3 PRNs both | only-cpp 21,30 only-py 3 | n_src diff 1 | max |d snr|/snr 0.1 | "
            "present flips 1 | max |d rate|/sigma 0.5, max |d rate| 0.25 Hz (1 with a rate "
            "on one side only) | floor ratio 1.250000",
        )

    def test_nothing_to_compare(self):
        self.assertTrue(
            fleet.coherent_diff({}, {}).startswith(
                "0 PRNs both | only-cpp - only-py - | n_src diff 0 | max |d snr|/snr - |"
            )
        )
        z = dict(
            deep_snr=0.0,
            n_src=3,
            present=False,
            rate_hz=1.0,
            rate_sigma_hz=0.0,
            floor=0.0,
        )
        self.assertIn(
            "max |d snr|/snr - | present flips 0 | max |d rate|/sigma -, max |d rate| 0 Hz "
            "| floor ratio -",
            fleet.coherent_diff({1: z}, {1: z}),
        )


class TestCheck(Harness):
    def _run(self, ctx):
        """One pass of the check at the moment it is due; the lines it logs."""
        ctx.coh_cpp["mode"] = ctx.args.coherent_cpp
        fleetdll.coherent_check_due(ctx.coh_cpp, self.now, 60.0)
        self.now += 60.0
        served = ctx.dllp.fcoh
        self.logs[:] = []
        fleetdll.coherent_cpp_check(ctx)
        self.assertIs(ctx.dllp.fcoh, served, "the served answer is untouched")
        return self.logs

    def test_the_same_windows_and_the_same_seed(self):
        for mode in (1, 2):
            self.urls[:] = []
            seen = []

            def gather(url):
                _, q = query(url)
                wins = [w for w in ALL_WINS if w <= int(q["win_hi"])][
                    -int(q["n_win"]) :
                ]
                seen.append((int(q["seed"]), wins))
                return reply(python_answer(int(q["seed"]), wins), wins)

            self.gets = gather
            self.assertEqual(
                self._run(new_ctx(mode)),
                [
                    "COH-CPP gal_e5a: 4 PRNs both | only-cpp - only-py - | n_src diff 0 | "
                    "max |d snr|/snr 0 | present flips 0 | max |d rate|/sigma 0, max "
                    "|d rate| 0 Hz | floor ratio 1.000000"
                ],
            )
            self.assertEqual(len(self.urls), 1)
            self.assertEqual(seen, [(int(self.now), WINS)])

    def test_a_difference_shows(self):
        def gather(url):
            seed = int(query(url)[1]["seed"])
            ans = python_answer(seed + 1)
            del ans[7]
            return reply(ans)

        self.gets = gather
        (line,) = self._run(new_ctx(1))
        self.assertIn("3 PRNs both | only-cpp - only-py 7 |", line)
        self.assertNotIn("floor ratio 1.000000", line)

    def test_other_windows_are_skipped_not_compared(self):
        for wins in (WINS[1:], WINS[:-1], [w - 1 for w in WINS]):
            self.gets = reply(wins=wins)
            (line,) = self._run(new_ctx(2))
            self.assertEqual(
                line,
                "COH-CPP gal_e5a: check skipped (windows differ: gather %d..%d, here "
                "%d..%d)" % (wins[0], wins[-1], WINS[0], WINS[-1]),
            )

    def test_a_raising_get_or_a_bad_reply_is_a_skip(self):
        for what, gets in list(failures().items()) + [
            ("null", _row("deep_snr", None)(reply())),
            ("unknown chain", {"chain": CHAIN, "n_win": N_WIN, "prns": {}}),
        ]:
            with self.subTest(what):
                self.gets = gets
                (line,) = self._run(new_ctx(2))
                self.assertRegex(line, r"^COH-CPP gal_e5a: check skipped \(.+\)$")

    def test_no_windows_here_is_a_skip_without_a_get(self):
        (line,) = self._run(new_ctx(2, client=telem.TelemClient(depth=8)))
        self.assertEqual(
            line, "COH-CPP gal_e5a: check skipped (no gathered windows here)"
        )
        self.assertEqual(self.urls, [])

    def test_the_explicit_windows_are_the_default_ones(self):
        """The check's source is the one the served Python path reads."""
        self.assertEqual(
            CLIENT.coherent_source(CHAIN, prns=PRNS, wins=WINS),
            CLIENT.coherent_source(CHAIN, prns=PRNS, n_win=N_WIN, lag=1),
        )
        self.assertEqual(CLIENT.coherent_source(CHAIN, wins=[]), ({}, 0))


class TestCheckSchedule(unittest.TestCase):
    def _run(self, states, t0, seconds, step=1.0):
        """{state index: [times due]} of the check on a clock ticking `step`."""
        due = {i: [] for i in range(len(states))}
        for k in range(int(seconds / step)):
            for i, st in enumerate(states):
                if fleetdll.coherent_check_due(st, t0 + k * step, 60.0):
                    due[i].append(t0 + k * step)
        return due

    def test_once_a_minute_and_never_together(self):
        """27 chains switched on in the same second, as a mode file does it."""
        states = [ChainContext().coh_cpp for _ in range(27)]
        due = self._run(states, NOW, 600)
        for i, ts in due.items():
            self.assertIn(len(ts), (9, 10), "chain %d" % i)
            self.assertEqual({b - a for a, b in zip(ts, ts[1:])}, {60.0})
        every = [t for ts in due.values() for t in ts]
        self.assertLessEqual(max(every.count(t) for t in every), 1)

    def test_not_all_at_once_after_a_spell_off(self):
        """Off clears the period, so switching on again does not find every chain overdue."""
        ctxs = [new_ctx(2) for _ in range(27)]
        states = [c.coh_cpp for c in ctxs]
        with mock.patch.object(fleetdll, "_log"):
            for c in ctxs:
                fleetdll.coherent_cpp_mode(c)
            self._run(states, NOW, 120)
            for c in ctxs:
                c.args.coherent_cpp = 0
                fleetdll.coherent_cpp_mode(c)
        due = self._run(states, NOW + 3600.0, 60)
        self.assertEqual([len(ts) for ts in due.values()].count(0), 0)
        self.assertEqual(sum(1 for ts in due.values() if NOW + 3600.0 in ts), 0)

    def test_the_state_is_each_chains_own(self):
        a, b = new_ctx(2), new_ctx(0)
        with mock.patch.object(fleetdll, "_log"):
            fleetdll.coherent_cpp_mode(a)
            fleetdll.coherent_cpp_mode(b)
        self.assertEqual((a.coh_cpp["mode"], b.coh_cpp["mode"]), (2, 0))

    def test_phases_from_many_threads(self):
        """Chains are threads of one process: no two may be given the same phase."""
        states = [ChainContext().coh_cpp for _ in range(64)]
        go = threading.Barrier(len(states))

        def first(st):
            go.wait()
            fleetdll.coherent_check_due(st, NOW, 60.0)

        ts = [threading.Thread(target=first, args=(st,)) for st in states]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        self.assertEqual(len({st["phase"] for st in states}), len(states))


# -- the FLEET-COH line --------------------------------------------------------------------


class TestLine(Harness):
    # The row pattern the sweep harvests read the broker log with.
    COH = re.compile(r"PRN (\d+) A (\d+)/\d+ \(best inst (\d+), floor ([\d.]+)\)")

    def _lines(self, mode, gets=None):
        ctx = new_ctx(mode)
        self.gets, self.logs[:] = gets, []
        fleetdll.coherent_combine(ctx)
        self.logs[:] = []
        instruments.instr_coherent_rows(ctx)
        return self.logs

    def test_the_source_ends_the_line(self):
        off = self._lines(0)
        (coh,) = self.logged("FLEET-COH: ")
        self.assertRegex(coh, r"\| B --$")
        self.assertEqual(len(self.COH.findall(coh)), 3)
        for mode, gets, src in (
            (1, None, "py"),
            (2, reply(), "cpp"),
            (2, failures()["timeout"], "py"),
        ):
            with self.subTest(mode=mode, src=src):
                got = self._lines(mode, gets)
                self.assertEqual(got[0], coh + " src " + src)
                self.assertEqual(got[0].count(" src "), 1)
                self.assertEqual(self.COH.findall(got[0]), self.COH.findall(coh))
                self.assertEqual(got[1:], off[1:], "FLEET-INST and FLEET-DROP")

    def test_no_line_without_a_detection(self):
        self.assertEqual(self._lines(2, reply({})), [])


if __name__ == "__main__":
    unittest.main(verbosity=1 if "-q" in sys.argv else 2)
