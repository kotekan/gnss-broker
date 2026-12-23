// The fleet ADR fold of one chain (fleetadr.py: records_of_frame, _irig_correct_hop, fold_record,
// _guard_score and the window loop of fold_windows), called from fleetadr.NativeFleetAdr by ctypes.
//
// fleetadr.py is the definition: this file gives the same bits, and test_fadr_native.py holds it to
// that. So the arithmetic below follows the Python expression by expression, in the same order:
//   - no fused multiply-add and no fast-math (native.py sets the flags);
//   - sums run in the order the Python's dicts were filled (senders in frame order, PRNs in the
//     order they first appear);
//   - a median is element n/2 of a stable sort; round() is half-to-even;
//   - quotients of integers are taken of the reduced remainder, as Fraction does.
// What it leaves to Python: which windows are ready, the guard's verdicts, the log and the published
// row. skip_ms is not here; a chain that uses it folds in Python.
//
// The caller holds one handle per chain and never enters it from two threads at once.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <limits>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr double PI = 3.141592653589793;
constexpr double TWO_PI = 2.0 * PI;
constexpr double FOUR_PI = 4.0 * PI;
constexpr int64_t NO_HOP = std::numeric_limits<int64_t>::min();
constexpr int N_SLOT = 14; // the record slots read, fleetadr._ROW_SLOTS
constexpr int GRID_KEEP = 4;

struct C {
    double r = 0.0, i = 0.0;
};
inline C operator+(C a, C b) { return {a.r + b.r, a.i + b.i}; }
inline C operator-(C a, C b) { return {a.r - b.r, a.i - b.i}; }
inline C operator*(C a, C b) { return {a.r * b.r - a.i * b.i, a.r * b.i + a.i * b.r}; }
inline C operator/(C a, double b) { return {a.r / b, a.i / b}; }
inline C conj(C a) { return {a.r, -a.i}; }
inline bool nz(C a) { return a.r != 0.0 || a.i != 0.0; }
inline double mag(C a) { return std::hypot(a.r, a.i); }
inline double phase(C a) { return std::atan2(a.i, a.r); }
inline C cis(double x) { return {std::cos(x), std::sin(x)}; }
/// Python's round(x) of a float, as a double (an int has no -0).
inline double pyround(double x) { return std::nearbyint(x) + 0.0; }
/// Python's x % m for m > 0.
inline double pymod(double x, double m) {
    double r = std::fmod(x, m);
    if (r != 0.0) {
        if (r < 0.0)
            r += m;
    } else {
        r = 0.0;
    }
    return r;
}

} // namespace

extern "C" {

struct FadrConf {
    int32_t slots[N_SLOT];
    int32_t hdr_bytes;
    int32_t full_cycle; // bool
    int32_t signs;
    int32_t rate_aid;
    int32_t min_inst;
    int32_t max_gap_rec;
    int32_t n_model; // 0: no time-code correction. Else models[] in the order Python scores them.
    int32_t model_on[3];
    double delay_s[3], resp_s[3], tau_s[3];
    int64_t shift_days[3];
    int64_t hps_num, hps_den;
    double fc;
    double dark_db, r_min, solo_r_min, lvl_decay_db_h, head_drive_max;
    int32_t r_min_inst, silent_min_rec, solo_pool_rec, lvl_ema_rec, lvl_warm_rec;
    int32_t rate_win, rate_min, rate_sure, rate_keep_rec;
    int32_t pad;
    double rate_r_min, rate_r_early;
};

struct FadrFrame {
    int64_t wstart0;
    uint64_t present;
    int64_t len;
    int32_t sender, n_rec, n_prn, row_total, hpr, fft_len, head_scale, pad;
};

struct FadrWindow {
    int64_t hpr, grid_hops;
    int32_t n_frame, pad;
};

struct FadrCall {
    double now;
    int64_t t0_i;
    double t0_f;
    int32_t has_t0, active, guard_reset, clear_sats;
    // out
    int64_t scaled, unsplit, guard_n;
    double guard_ss[3];
};

struct FadrSat {
    int64_t hop, hop0, arc, n, n_flip;
    double adr, trim, res, t;
    int32_t prn, n_inst, n_silent, silent;
    double proj_sum;
    int64_t proj_n, proj_k, proj_src;
    double abs_frac, abs_spread, abs0_frac, abs0_spread;
    int32_t abs_n, abs0_n; // 0: none
    int32_t n_grid, has_break;
    int64_t grid_hop[GRID_KEEP], grid_arc[GRID_KEEP], grid_n[GRID_KEEP];
    double grid_adr[GRID_KEEP];
    // the last arc's end, when it ended in this call
    int64_t brk_hop, brk_n_rec, brk_dark, brk_silent, brk_noenergy, brk_usable, brk_vouch;
    double brk_gap;
    double brk_lag[3];
    int32_t brk_n_lag, brk_flip;
};
}

namespace {

struct Rec {
    int sender;
    bool sgn; // the replica took its data signs, or the chain has none
    double dop, trim, cost, ang0, phi0, hf;
    C S, A, H;
    int64_t k, src;
};

struct AbsIn {
    C A;
    double ang0, phi0;
};

struct Abs {
    double frac = 0.0, spread = 0.0;
    int n = 0;
};

Abs fleet_abs(const std::vector<AbsIn>& in, double mod) {
    const double m = 1.0 / mod;
    C z;
    double w = 0.0;
    int n = 0;
    for (const AbsIn& v : in) {
        if (!nz(v.A) || v.ang0 - v.ang0 != 0.0 || v.phi0 - v.phi0 != 0.0)
            continue;
        const double a = mag(v.A);
        const C e = cis(m * ((v.ang0 - v.phi0) - phase(v.A)));
        z = z + C{a * e.r, a * e.i};
        w += a;
        n++;
    }
    if (n == 0)
        return {};
    const double r = std::min(mag(z) / w, 1.0);
    const double frac = nz(z) ? pymod(phase(z) / (TWO_PI * m), mod) : 0.0;
    const double spread = std::sqrt(-2.0 * std::log(std::max(r, 1e-12))) / (TWO_PI * m);
    return {frac, spread, n};
}

/// Element n/2 of the sorted values.
double median(std::vector<double>& tmp, const std::vector<double>& x) {
    tmp = x;
    std::stable_sort(tmp.begin(), tmp.end());
    return tmp[tmp.size() / 2];
}

/// The IRIG-B line's imprint (irigcode.IrigModel).
class Irig {
public:
    double delay_s = 0.0, d = 0.0, tau = 0.0;
    int64_t shift = 0;

    /// The unit phasor a segment [u, v) after the UTC second `base` reads for the code.
    C phasor(double u, double v, double fc, int64_t base) {
        const double m = std::min(1.0, std::max(0.0, line_mean(u, v, base)));
        const C e = cis(TWO_PI * fc * delay_s);
        const C z{(1.0 - m) + m * e.r, m * e.i};
        return z / mag(z);
    }

private:
    struct Second {
        int64_t sec = NO_HOP;
        double a[100], b[100];
    };
    Second _cache[4];

    const Second& pulses(int64_t sec) {
        Second& s = _cache[sec & 3];
        if (s.sec == sec)
            return s;
        int w[100] = {0};
        w[0] = 2;
        for (int e = 9; e < 100; e += 10)
            w[e] = 2;
        const int64_t sod = ((sec % 86400) + 86400) % 86400;
        const time_t gt = (time_t)(sec - shift * 86400);
        struct tm gm;
        gmtime_r(&gt, &gm);
        const int doy = gm.tm_yday + 1, yy = (gm.tm_year + 1900) % 100;
        const int s_ = sod % 60, mi = (sod / 60) % 60, hr = (sod / 3600) % 24;
        const int put[11][3] = {
            {1, s_ % 10, 4},         {6, s_ / 10, 3},  {10, mi % 10, 4},  {15, mi / 10, 3},
            {20, hr % 10, 4},        {25, hr / 10, 2}, {30, doy % 10, 4}, {35, (doy / 10) % 10, 4},
            {40, doy / 100, 2},      {50, yy % 10, 4}, {55, yy / 10, 4},
        };
        for (const auto& p : put)
            for (int b = 0; b < p[2]; b++)
                w[p[0] + b] = (p[1] >> b) & 1;
        int ones = 0;
        for (int e = 1; e < 75; e++)
            ones += w[e] == 1;
        w[75] = ones & 1;
        for (int b = 0; b < 9; b++)
            w[80 + b] = (sod >> b) & 1;
        for (int b = 9; b < 17; b++)
            w[90 + b - 9] = (sod >> b) & 1;
        static const double WIDTH[3] = {0.002, 0.005, 0.008};
        for (int e = 0; e < 100; e++) {
            s.a[e] = 0.010 * e + d;
            s.b[e] = 0.010 * e + d + WIDTH[w[e]];
        }
        s.sec = sec;
        return s;
    }

    /// Integral over (-inf, t] of the low-passed unit pulse [a, b).
    double integral(double t, double a, double b) const {
        if (t <= a)
            return 0.0;
        if (tau <= 0.0)
            return std::min(t, b) - a;
        if (t < b)
            return (t - a) - tau * (1.0 - std::exp(-(t - a) / tau));
        return (b - a) - tau * (1.0 - std::exp(-(b - a) / tau)) * std::exp(-(t - b) / tau);
    }

    double line_mean(double u, double v, int64_t base) {
        if (!(v > u))
            return v == u ? line_mean(u, u + 1e-9, base) : 0.0;
        double acc = 0.0;
        const double tail = 10.0 * tau;
        const double lo = u - 0.0081 - tail - d;
        const int64_t e_lo = (int64_t)std::floor(lo * 100.0);
        const int64_t e_hi = (int64_t)std::floor((v - d) * 100.0);
        for (int64_t ge = e_lo; ge <= e_hi; ge++) {
            int64_t sec = ge / 100, e = ge % 100;
            if (e < 0) {
                e += 100;
                sec--;
            }
            const Second& p = pulses(base + sec);
            const double a = p.a[e] + (double)sec, b = p.b[e] + (double)sec;
            if (a >= v || b + tail < u)
                continue;
            acc += integral(v, a, b) - integral(u, a, b);
        }
        return acc / (v - u);
    }
};

/// What a satellite's arc keeps of one sender.
struct Inst {
    int64_t hop = NO_HOP; // of its last record seen
    double dop = 0.0;
    C S, A, H;
    bool sgn = true;
    bool has_x = false;
    double x = 0.0;     // its own continuous residual phase, cycles
    double lvl = 0.0;   // the level of its prompt power, dB
    int64_t lvl_n = 0;  // records learned
};

/// fleetadr.SatAdr: the fields are described there.
struct Sat {
    int prn = 0;
    int64_t hop = NO_HOP, hop0 = 0, arc = 0, n = 0, n_flip = 0;
    double adr = 0.0, trim = 0.0, res = 0.0, t = 0.0;
    int n_inst = 0, n_silent = 0, run = 0;
    bool silent = false, pclean = false;
    int64_t dark = 0, dark_silent = 0, noenergy = 0;
    std::vector<Inst> inst;
    std::vector<std::pair<C, int>> zq; // min_inst 1
    double proj_sum = 0.0;
    int64_t proj_n = 0, proj_k = 0, proj_src = 0;
    Abs abs0;
    std::vector<AbsIn> abs_last;
    std::vector<C> rq;
    C rz;
    double rate = 0.0;
    struct Grid {
        int64_t hop, arc, n;
        double adr;
    };
    std::vector<Grid> grid;
    bool broke = false;
    int64_t brk_hop = 0, brk_n_rec = 0, brk_dark = 0, brk_silent = 0, brk_noenergy = 0;
    int64_t brk_usable = 0, brk_vouch = 0;
    double brk_gap = 0.0, brk_lag[3] = {0.0, 0.0, 0.0};
    int brk_n_lag = 0;
    bool brk_flip = false;
};

/// The records of one hop: per wanted PRN those of its senders, and the PRNs in order of arrival.
struct Hop {
    int64_t hop;
    std::vector<int> order;
    std::vector<std::vector<Rec>> recs;
};

/// CPython's compensated sum of floats (sum(), 3.12 on; of complex numbers 3.14 on).
struct Sum {
    double hi, lo = 0.0;
    explicit Sum(double x) : hi(x) {}
    void add(double x) {
        const double t = hi + x;
        if (std::fabs(hi) >= std::fabs(x))
            lo += (hi - t) + x;
        else
            lo += (x - t) + hi;
        hi = t;
    }
    double value() const { return lo != 0.0 && std::isfinite(lo) ? hi + lo : hi; }
};

class Fadr {
public:
    explicit Fadr(const FadrConf& c) : _c(c) {
        for (int m = 0; m < c.n_model; m++) {
            _irig[m].delay_s = c.delay_s[m];
            _irig[m].d = c.resp_s[m];
            _irig[m].tau = c.tau_s[m];
            _irig[m].shift = c.shift_days[m];
        }
        _hps = (double)c.hps_num / (double)c.hps_den;
    }

    void fold(FadrCall& call, const char* const* bufs, const FadrFrame* frames,
              const FadrWindow* wins, int n_win, const int32_t* want, int n_want) {
        if (call.clear_sats)
            _sats.clear();
        if (call.guard_reset) {
            _g_n = 0;
            _g_ss[0] = _g_ss[1] = _g_ss[2] = 0.0;
        }
        _call = &call;
        _want.clear();
        for (int i = 0; i < n_want; i++)
            _want[want[i]] = i;
        _want_prn.assign(want, want + n_want);
        for (auto& s : _sats) {
            s->proj_sum = 0.0;
            s->proj_n = s->proj_k = s->proj_src = 0;
            s->broke = false;
        }
        for (int w = 0; w < n_win; w++) {
            window(bufs, frames, wins[w]);
            bufs += wins[w].n_frame;
            frames += wins[w].n_frame;
        }
        _sats.erase(std::remove_if(_sats.begin(), _sats.end(),
                                   [&](const auto& s) { return call.now - s->t > 30.0; }),
                    _sats.end());
        call.guard_n = _g_n;
        for (int m = 0; m < 3; m++)
            call.guard_ss[m] = _g_ss[m];
    }

    int state(FadrSat* out, int max) const {
        const double mod = _c.full_cycle ? 1.0 : 0.5;
        int n = 0;
        for (const auto& p : _sats) {
            if (n >= max)
                break;
            const Sat& s = *p;
            FadrSat& o = out[n++];
            std::memset(&o, 0, sizeof(o));
            o.hop = s.hop;
            o.hop0 = s.hop0;
            o.arc = s.arc;
            o.n = s.n;
            o.n_flip = s.n_flip;
            o.adr = s.adr;
            o.trim = s.trim;
            o.res = s.res;
            o.t = s.t;
            o.prn = s.prn;
            o.n_inst = s.n_inst;
            o.n_silent = s.n_silent;
            o.silent = s.silent;
            o.proj_sum = s.proj_sum;
            o.proj_n = s.proj_n;
            o.proj_k = s.proj_k;
            o.proj_src = s.proj_src;
            const Abs a = fleet_abs(s.abs_last, mod);
            o.abs_frac = a.frac;
            o.abs_spread = a.spread;
            o.abs_n = a.n;
            o.abs0_frac = s.abs0.frac;
            o.abs0_spread = s.abs0.spread;
            o.abs0_n = s.abs0.n;
            o.n_grid = (int)s.grid.size();
            for (int g = 0; g < o.n_grid; g++) {
                o.grid_hop[g] = s.grid[g].hop;
                o.grid_arc[g] = s.grid[g].arc;
                o.grid_n[g] = s.grid[g].n;
                o.grid_adr[g] = s.grid[g].adr;
            }
            o.has_break = s.broke;
            if (s.broke) {
                o.brk_hop = s.brk_hop;
                o.brk_n_rec = s.brk_n_rec;
                o.brk_dark = s.brk_dark;
                o.brk_silent = s.brk_silent;
                o.brk_noenergy = s.brk_noenergy;
                o.brk_usable = s.brk_usable;
                o.brk_vouch = s.brk_vouch;
                o.brk_gap = s.brk_gap;
                o.brk_n_lag = s.brk_n_lag;
                for (int j = 0; j < s.brk_n_lag; j++)
                    o.brk_lag[j] = s.brk_lag[j];
                o.brk_flip = s.brk_flip;
            }
        }
        return n;
    }

    int n_sats() const { return (int)_sats.size(); }

    /// For the tests: what the fold remembers of a satellite and never publishes.
    bool probe(int prn, int sender, double* out) const {
        for (const auto& s : _sats)
            if (s->prn == prn && (size_t)sender < s->inst.size()) {
                const Inst& in = s->inst[sender];
                const double v[8] = {in.lvl,         (double)in.lvl_n, in.has_x ? 1.0 : 0.0,
                                     in.has_x ? in.x : 0.0, s->rate,   (double)s->run,
                                     (double)s->dark, (double)s->noenergy};
                std::copy(v, v + 8, out);
                return true;
            }
        return false;
    }

private:
    /// One telemetry window: its senders' records by hop, then every hop folded in order.
    void window(const char* const* bufs, const FadrFrame* frames, const FadrWindow& w) {
        for (Hop& h : _hops) {
            for (int i : h.order)
                h.recs[i].clear();
            h.order.clear();
        }
        _n_hop = 0;
        // a new satellite's index, or a PRN set of another size
        for (int i = 0; i < w.n_frame; i++)
            decode(bufs[i], frames[i]);
        _order.resize(_n_hop);
        for (size_t i = 0; i < _n_hop; i++)
            _order[i] = i;
        std::sort(_order.begin(), _order.end(),
                  [&](size_t a, size_t b) { return _hops[a].hop < _hops[b].hop; });
        for (size_t i : _order)
            hop(_hops[i], w.hpr, w.grid_hops);
    }

    Hop& hop_of(int64_t hop) {
        for (size_t i = 0; i < _n_hop; i++)
            if (_hops[i].hop == hop)
                return _hops[i];
        if (_n_hop == _hops.size())
            _hops.emplace_back();
        Hop& h = _hops[_n_hop++];
        h.hop = hop;
        if (h.recs.size() < _want_prn.size())
            h.recs.resize(_want_prn.size());
        return h;
    }

    /// records_of_frame: the wanted rows of one sender's frame, added to their hops.
    void decode(const char* buf, const FadrFrame& f) {
        const int64_t row_bytes = (int64_t)f.row_total * 4;
        if (_c.hdr_bytes + f.n_rec * f.n_prn * row_bytes > f.len || f.n_rec > 64)
            return;
        auto has = [&](int r) { return ((f.present >> r) & 1) != 0; };
        auto slot = [&](int r, int p, int s) {
            float x;
            std::memcpy(&x, buf + _c.hdr_bytes + (r * (int64_t)f.n_prn + p) * row_bytes + 4 * s, 4);
            return (double)x;
        };
        int r0 = 0;
        while (r0 < f.n_rec && !has(r0))
            r0++;
        if (r0 == f.n_rec)
            return;
        // the PRN map, from the first filled slot (TelemFrame._index)
        _rows.clear();
        for (int p = 0; p < f.n_prn; p++) {
            const double x = slot(r0, p, 0) + 0.5;
            if (!(x >= 1.0 && x < 1e6))
                continue;
            const auto it = _want.find((int)x);
            if (it == _want.end())
                continue;
            bool dup = false;
            for (Row& q : _rows)
                if (q.want == it->second) {
                    q.p = p;
                    dup = true;
                }
            if (!dup)
                _rows.push_back({it->second, p, false, false, 0.0, {}});
        }
        _first.clear(); // the rows in the order of their first valid record
        bool lost = false;
        for (int r = 0; r < f.n_rec; r++) {
            if (!has(r)) {
                lost = true;
                continue;
            }
            const int64_t hop =
                (f.wstart0 + (int64_t)r * f.hpr * f.fft_len) / (int64_t)f.fft_len;
            hop_of(hop); // the hop exists though no row of it may
            for (size_t i = 0; i < _rows.size(); i++) {
                Row& q = _rows[i];
                double v[N_SLOT];
                for (int s = 0; s < N_SLOT; s++)
                    v[s] = slot(r, q.p, _c.slots[s]);
                const double dop = v[0], p_re = v[1], p_im = v[2], e = v[3], h_re = v[4], h_im = v[5],
                             h_e = v[6], trim = v[7], x = dop + p_re + p_im + e + h_re + h_im + trim;
                double cost = v[11], k = v[12], src = v[13];
                if (e <= 0.0 || x - x != 0.0) {
                    if (f.head_scale && !q.seen)
                        q.seen = true, q.known = false; // it may have run, and the pack latched there
                    continue;
                }
                const double y = cost + k + src;
                if (y - y != 0.0)
                    cost = k = src = 0.0;
                Rec o;
                o.sender = f.sender;
                o.dop = dop;
                o.trim = trim;
                o.cost = cost;
                o.k = (int64_t)k;
                o.src = (int64_t)src;
                o.ang0 = v[9];
                o.phi0 = v[10];
                o.sgn = !_c.signs || v[8] == 1.0;
                o.A = {p_re / e, p_im / e};
                o.H = {h_re / e, h_im / e};
                o.hf = 0.0 < h_e && h_e < e && h_e - h_e == 0.0 ? h_e / e : 1.0;
                if (!nz(o.H)) {
                    o.H = o.A;
                    o.hf = 1.0;
                }
                bool have_s = false;
                if (f.head_scale) {
                    if (!q.seen) {
                        q.seen = true;
                        q.known = !lost;
                        q.hf0 = o.hf;
                    }
                    if (o.hf < 1.0) {
                        if (!q.known || o.hf > q.hf0 * _c.head_drive_max * _c.head_drive_max) {
                            o.S = _c.full_cycle ? o.A : squared(o.A, o.H);
                            have_s = true;
                            o.H = o.A;
                            o.hf = 1.0;
                            _call->unsplit++;
                        } else {
                            o.H = o.H / std::sqrt(o.hf);
                            _call->scaled++;
                        }
                    }
                }
                if (!have_s)
                    o.S = _c.full_cycle ? o.A : squared(o.A, o.H);
                if (q.recs.empty())
                    _first.push_back(i);
                q.recs.emplace_back(hop, o);
            }
        }
        for (size_t i : _first)
            for (const auto& hr : _rows[i].recs) {
                Hop& h = hop_of(hr.first);
                std::vector<Rec>& to = h.recs[_rows[i].want];
                if (to.empty())
                    h.order.push_back(_rows[i].want);
                to.push_back(hr.second);
            }
    }

    static C squared(C A, C H) {
        const C T = A - H;
        return H * H + T * T;
    }

    double record_seconds(int64_t hpr) const {
        return (double)(hpr * _c.hps_den) / (double)_c.hps_num;
    }

    void hop(Hop& h, int64_t hpr, int64_t grid_hops) {
        double exc[3] = {0.0, 0.0, 0.0};
        const bool have_exc = _c.n_model > 0 && _call->has_t0 && _c.fc != 0.0;
        if (have_exc)
            irig_correct(h, hpr, exc);
        const bool have_prev = _exc_hop == h.hop - hpr && _have_exc_prev;
        const double prev[3] = {_exc_prev[0], _exc_prev[1], _exc_prev[2]};
        for (int m = 0; m < 3; m++)
            _exc_prev[m] = exc[m];
        _have_exc_prev = have_exc;
        _exc_hop = h.hop;
        for (auto& s : _sats) {
            const auto it = _want.find(s->prn);
            if (it != _want.end() && h.recs[it->second].empty() && s->hop != NO_HOP)
                s->noenergy++;
        }
        for (int w : h.order) {
            const std::vector<Rec>& recs = h.recs[w];
            Sat& st = sat(_want_prn[w]);
            for (const Rec& v : recs) {
                if (v.cost >= 0.0) {
                    st.proj_sum += v.cost;
                    st.proj_n++;
                }
                if (v.k > st.proj_k)
                    st.proj_k = v.k;
                st.proj_src |= v.src;
            }
            const double res0 = st.res;
            const bool ok = record(st, h.hop, recs, hpr, grid_hops);
            if (ok && have_exc)
                guard_score(st, h.hop, hpr, res0, exc, have_prev ? prev : nullptr);
            st.t = _call->now;
        }
    }

    Sat& sat(int prn) {
        for (auto& s : _sats)
            if (s->prn == prn)
                return *s;
        _sats.push_back(std::make_unique<Sat>());
        _sats.back()->prn = prn;
        return *_sats.back();
    }

    /// The model in force taken out of the hop's records; exc[]: every model's whole-record excursion.
    void irig_correct(Hop& h, int64_t hpr, double* exc) {
        // _rec_time: the whole UTC second and the seconds after it, at full precision
        const __int128 num = (__int128)h.hop * _c.hps_den;
        __int128 qi = num / _c.hps_num, rem = num % _c.hps_num;
        if (rem < 0) {
            rem += _c.hps_num;
            qi--;
        }
        double t = _call->t0_f + (double)(int64_t)rem / (double)_c.hps_num;
        int64_t base = _call->t0_i + (int64_t)qi;
        if (t >= 1.0) {
            base++;
            t -= 1.0;
        }
        const double dur = record_seconds(hpr);
        for (int m = 0; m < _c.n_model; m++)
            exc[m] = _c.model_on[m] ? phase(_irig[m].phasor(t, t + dur, _c.fc, base)) / TWO_PI : 0.0;
        const int act = _call->active;
        if (act < 0 || !_c.model_on[act])
            return;
        const C r_all = cis(-2.0 * PI * exc[act]);
        for (int w : h.order) {
            std::vector<Rec>& recs = h.recs[w];
            _hf.clear();
            for (const Rec& v : recs)
                _hf.push_back(v.hf);
            const double hf = median(_tmp, _hf);
            const bool split = !_c.full_cycle && 1e-6 < hf && hf < 1.0 - 1e-6;
            C rh, rt;
            if (split) {
                const double u = t + hf * dur;
                rh = conj(_irig[act].phasor(t, u, _c.fc, base));
                rt = conj(_irig[act].phasor(u, t + dur, _c.fc, base));
            }
            for (Rec& v : recs) {
                C A2, H2;
                if (!split || !(1e-6 < v.hf && v.hf < 1.0 - 1e-6)) {
                    A2 = v.A * r_all;
                    H2 = v.H * r_all;
                } else {
                    H2 = v.H * rh;
                    A2 = H2 + (v.A - v.H) * rt;
                }
                v.S = _c.full_cycle ? A2 : squared(A2, H2);
                v.A = A2;
                v.H = H2;
            }
        }
    }

    /// _guard_score: one record's fleet increment under every model, second-differenced.
    void guard_score(const Sat& st, int64_t hop, int64_t hpr, double res0, const double* exc,
                     const double* prev) {
        if (!prev || st.silent || st.n < 50) {
            _g_inc.erase(st.prn);
            return;
        }
        const int act = _call->active, nm = _c.n_model;
        const double dres = st.res - res0;
        Inc now;
        now.hop = hop;
        for (int k = 0; k < nm; k++)
            now.v[k] = dres + (exc[act] - prev[act]) - (exc[k] - prev[k]);
        const auto it = _g_inc.find(st.prn);
        const bool had = it != _g_inc.end();
        const Inc last = had ? it->second : Inc();
        _g_inc[st.prn] = now;
        if (!had || last.hop != hop - hpr)
            return;
        double d2[3], least = std::numeric_limits<double>::infinity();
        for (int k = 0; k < nm; k++) {
            d2[k] = now.v[k] - last.v[k];
            least = std::min(least, std::fabs(d2[k]));
        }
        if (least > 0.06)
            return;
        for (int k = 0; k < nm; k++)
            _g_ss[k] += d2[k] * d2[k];
        _g_n++;
    }

    /// fold_record: its notes are in fleetadr.py.
    bool record(Sat& st, int64_t hop, const std::vector<Rec>& recs, int64_t hpr, int64_t grid_hops) {
        const bool fc = _c.full_cycle;
        const double decay_db = _c.lvl_decay_db_h * ((double)hpr / _hps) / 3600.0;
        const double div = fc ? TWO_PI : FOUR_PI, per = fc ? 1.0 : 0.5, db_k = fc ? 20.0 : 10.0;
        const int64_t before = hop - hpr, prev = st.hop;
        const bool contiguous =
            prev != NO_HOP && 0 < hop - prev && hop - prev <= _c.max_gap_rec * hpr;
        const double dt = contiguous ? (double)(hop - prev) / _hps : 0.0;
        const double n_step = contiguous ? (double)(hop - prev) / (double)hpr : 0.0;
        const double pred = _c.rate_aid ? st.rate * n_step : 0.0;
        const double x0 = st.res;
        C z;
        int n_r = 0;
        _drops.clear();
        _dips.clear();
        _live.clear();
        _vouch.clear();
        _dcmd.clear();
        _vtrim.clear();
        _xs.clear();
        _per.clear();
        for (const Rec& v : recs)
            if ((size_t)v.sender >= st.inst.size())
                st.inst.resize(v.sender + 1);
        for (size_t ri = 0; ri < recs.size(); ri++) {
            const Rec& v = recs[ri];
            const C s = v.S;
            if (!nz(s))
                continue;
            _live.push_back(ri);
            Inst& in = st.inst[v.sender];
            if (in.hop != NO_HOP && nz(in.S)) {
                const bool sq = fc && (!v.sgn || !in.sgn);
                C d;
                double s_div = div, s_per = per;
                if (sq) {
                    d = squared(v.A, v.H) * conj(squared(in.A, in.H));
                    s_div = FOUR_PI;
                    s_per = 0.5;
                } else {
                    d = s * conj(in.S);
                }
                if (in.hop == before && nz(d)) {
                    const C u = d / mag(d);
                    z = z + (fc && !sq ? u * u : u);
                    n_r++;
                }
                if (contiguous && in.hop == prev) {
                    _vouch.push_back(v.sender);
                    _dcmd.push_back(in.dop * dt);
                    _vtrim.push_back(v.trim);
                    double inc = phase(d) / s_div;
                    if (pred != 0.0)
                        inc += s_per * pyround((pred - inc) / s_per);
                    _xs.push_back((in.has_x ? in.x : x0) + inc);
                    _per.push_back(s_per);
                }
            }
            const double p_db = db_k * std::log10(mag(s));
            if (in.lvl_n == 0) {
                in.lvl = p_db;
                in.lvl_n = 1;
            } else if (in.lvl_n < _c.lvl_warm_rec) {
                learn(in, p_db);
            } else {
                _drops.push_back(p_db - in.lvl);
                if (p_db >= in.lvl - _c.dark_db)
                    learn(in, p_db);
                else
                    _dips.emplace_back(v.sender, p_db);
            }
        }
        bool coherent;
        if (_c.min_inst == 1) {
            st.zq.emplace_back(z, n_r);
            if ((int)st.zq.size() > _c.solo_pool_rec)
                st.zq.erase(st.zq.begin(), st.zq.end() - _c.solo_pool_rec);
            // sum() starts at the integer 0: 0 + the first, then the compensated sum
            Sum zr(0.0 + st.zq[0].first.r), zi(st.zq[0].first.i);
            int64_t nt = st.zq[0].second;
            for (size_t i = 1; i < st.zq.size(); i++) {
                zr.add(st.zq[i].first.r);
                zi.add(st.zq[i].first.i);
                nt += st.zq[i].second;
            }
            coherent = nt >= _c.r_min_inst
                       && mag({zr.value(), zi.value()}) >= _c.solo_r_min * (double)nt;
            const bool incoherent = nt >= _c.r_min_inst && !coherent;
            st.run = (st.silent ? coherent : incoherent) ? st.run + 1 : 0;
            if (st.run >= _c.silent_min_rec) {
                st.silent = !st.silent;
                st.run = 0;
            }
        } else {
            coherent = n_r >= _c.r_min_inst && mag(z) >= _c.r_min * (double)n_r;
            const bool incoherent = n_r >= _c.r_min_inst && !coherent;
            const bool down =
                (int)_drops.size() >= _c.r_min_inst && median(_tmp, _drops) < -_c.dark_db;
            if (!st.silent) {
                st.run = down && incoherent ? st.run + 1 : 0;
                if (st.run >= _c.silent_min_rec) {
                    st.silent = true;
                    st.run = 0;
                }
            } else if (!down) {
                st.silent = false;
                st.run = 0;
            } else {
                st.run = coherent ? st.run + 1 : 0;
                if (st.run >= _c.silent_min_rec) {
                    st.silent = false;
                    st.run = 0;
                }
            }
        }
        for (const auto& dip : _dips) {
            Inst& in = st.inst[dip.first];
            if (coherent)
                learn(in, dip.second);
            else
                in.lvl -= decay_db;
        }
        st.n_silent = st.silent ? (int)_live.size() : 0;
        if (st.silent) {
            _live.clear();
            _vouch.clear();
            _dcmd.clear();
            _vtrim.clear();
            _xs.clear();
        }
        const int n_usable = (int)_live.size();
        if (n_usable < _c.min_inst) {
            st.dark++;
            if (st.silent)
                st.dark_silent++;
            remember(st, hop, recs);
            return false;
        }
        const int n_vouch = (int)_vouch.size();
        bool flip = false, plain = true;
        double dcmd = 0.0, trim = 0.0, res = 0.0;
        if (n_vouch >= _c.min_inst) {
            dcmd = median(_tmp, _dcmd);
            trim = median(_tmp, _vtrim);
            res = median(_tmp, _xs);
            bool slipped = false;
            for (int k = 0; k < n_vouch; k++)
                if (std::fabs(_xs[k] - res) > 0.3) {
                    _xs[k] -= pyround((_xs[k] - res) / _per[k]) * _per[k];
                    slipped = true;
                }
            if (slipped) {
                res = median(_tmp, _xs);
                for (double& x : _xs)
                    if (std::fabs(x - res) > 0.3)
                        x = res;
            }
            for (double p : _per)
                plain = plain && p == per;
            flip = fc && plain && std::fabs(res - st.res - pred) > 0.25;
        }
        bool ok;
        if (n_vouch >= _c.min_inst && !flip) {
            for (int k = 0; k < n_vouch; k++) {
                st.inst[_vouch[k]].x = _xs[k];
                st.inst[_vouch[k]].has_x = true;
            }
            for (size_t ri : _live) {
                Inst& in = st.inst[recs[ri].sender];
                if (!in.has_x) {
                    in.x = res;
                    in.has_x = true;
                }
            }
            st.dark = st.dark_silent = st.noenergy = 0;
            const double dres = res - st.res;
            st.adr += dcmd - dres;
            st.res += dres;
            st.trim += trim;
            st.n++;
            if (_c.rate_aid && n_step == 1.0 && plain) {
                if (st.pclean) {
                    const C u = cis(TWO_PI * dres / per);
                    st.rq.push_back(u);
                    st.rz = st.rz + u;
                    if ((int)st.rq.size() > _c.rate_win) {
                        st.rz = st.rz - st.rq.front();
                        st.rq.erase(st.rq.begin());
                    }
                }
                const int nq = (int)st.rq.size();
                if (nq >= _c.rate_min) {
                    const double r_min = nq >= _c.rate_sure ? _c.rate_r_min : _c.rate_r_early;
                    st.rate = mag(st.rz) >= r_min * (double)nq ? per * phase(st.rz) / TWO_PI : 0.0;
                }
            }
            ok = true;
        } else {
            if (prev != NO_HOP)
                arc_end(st, hop, recs, hpr, n_usable, n_vouch, flip);
            st.dark = st.dark_silent = st.noenergy = 0;
            st.arc++;
            st.hop0 = hop;
            st.adr = st.trim = st.res = 0.0;
            for (Inst& in : st.inst)
                in.has_x = false;
            for (size_t ri : _live) {
                st.inst[recs[ri].sender].x = 0.0;
                st.inst[recs[ri].sender].has_x = true;
            }
            st.n = 1;
            abs_inputs(recs, st.abs_last);
            st.abs0 = fleet_abs(st.abs_last, per);
            st.rq.clear();
            st.rz = C();
            if (prev == NO_HOP || hop - prev > _c.rate_keep_rec * hpr)
                st.rate = 0.0;
            ok = false;
        }
        st.hop = hop;
        st.n_inst = n_usable;
        abs_inputs(recs, st.abs_last);
        st.pclean = true;
        remember(st, hop, recs);
        // an instance that left rejoins at the fleet's phase
        _here.assign(st.inst.size(), 0);
        for (size_t ri : _live)
            _here[recs[ri].sender] = 1;
        for (size_t i = 0; i < st.inst.size(); i++)
            if (!_here[i])
                st.inst[i].has_x = false;
        if (hop % grid_hops == 0) {
            st.grid.push_back({hop, st.arc, st.n, st.adr});
            if (st.grid.size() > GRID_KEEP)
                st.grid.erase(st.grid.begin());
        }
        return ok;
    }

    void learn(Inst& in, double p_db) {
        in.lvl += (p_db - in.lvl) / (double)std::min<int64_t>(in.lvl_n + 1, _c.lvl_ema_rec);
        in.lvl_n++;
    }

    static void remember(Sat& st, int64_t hop, const std::vector<Rec>& recs) {
        for (const Rec& v : recs) {
            Inst& in = st.inst[v.sender];
            in.hop = hop;
            in.dop = v.dop;
            in.S = v.S;
            in.A = v.A;
            in.H = v.H;
            in.sgn = v.sgn;
        }
    }

    void abs_inputs(const std::vector<Rec>& recs, std::vector<AbsIn>& out) const {
        out.clear();
        for (size_t ri : _live)
            if (recs[ri].sgn)
                out.push_back({recs[ri].A, recs[ri].ang0, recs[ri].phi0});
    }

    void arc_end(Sat& st, int64_t hop, const std::vector<Rec>& recs, int64_t hpr, int n_usable,
                 int n_vouch, bool flip) {
        st.broke = true;
        st.brk_hop = hop;
        st.brk_n_rec = st.n;
        st.brk_gap = (double)(hop - st.hop) / (double)hpr;
        st.brk_dark = st.dark;
        st.brk_silent = st.dark_silent;
        st.brk_noenergy = st.noenergy;
        st.brk_usable = n_usable;
        st.brk_vouch = n_vouch;
        _seen.clear();
        for (const Rec& v : recs)
            _seen.push_back(st.inst[v.sender].hop == NO_HOP ? 0 : st.inst[v.sender].hop);
        std::sort(_seen.begin(), _seen.end());
        const size_t n = std::min<size_t>(3, _seen.size());
        st.brk_n_lag = (int)n;
        for (size_t j = 0; j < n; j++)
            st.brk_lag[j] = (double)(hop - _seen[_seen.size() - n + j]) / (double)hpr;
        st.brk_flip = flip;
        if (flip)
            st.n_flip++;
    }

    struct Row {
        int want, p;
        bool seen, known; // the first running record's head share: read, and good
        double hf0;
        std::vector<std::pair<int64_t, Rec>> recs;
    };
    struct Inc {
        int64_t hop = 0;
        double v[3] = {0.0, 0.0, 0.0};
    };

    const FadrConf _c;
    double _hps;
    Irig _irig[3];
    std::vector<std::unique_ptr<Sat>> _sats; // in the order they were first seen
    FadrCall* _call = nullptr;
    std::unordered_map<int, int> _want; // PRN -> index into _want_prn
    std::vector<int> _want_prn;
    std::vector<Hop> _hops; // the first _n_hop are the window's
    size_t _n_hop = 0;
    std::vector<size_t> _order, _first, _live;
    std::vector<Row> _rows;
    double _exc_prev[3] = {0.0, 0.0, 0.0};
    bool _have_exc_prev = false;
    int64_t _exc_hop = NO_HOP;
    std::unordered_map<int, Inc> _g_inc;
    double _g_ss[3] = {0.0, 0.0, 0.0};
    int64_t _g_n = 0;
    // scratch of record()
    std::vector<double> _tmp, _hf, _drops, _dcmd, _vtrim, _xs, _per;
    std::vector<std::pair<int, double>> _dips;
    std::vector<int> _vouch;
    std::vector<int64_t> _seen;
    std::vector<char> _here;
};

} // namespace

extern "C" {

/// The struct sizes the caller must agree with: conf, frame, window, call, sat.
void fadr_sizes(int32_t* out) {
    out[0] = sizeof(FadrConf);
    out[1] = sizeof(FadrFrame);
    out[2] = sizeof(FadrWindow);
    out[3] = sizeof(FadrCall);
    out[4] = sizeof(FadrSat);
}

void* fadr_new(const FadrConf* c) {
    return new Fadr(*c);
}

void fadr_free(void* h) {
    delete static_cast<Fadr*>(h);
}

/// Folds the windows; returns the number of satellites held, for fadr_state.
int fadr_fold(void* h, FadrCall* call, const char* const* bufs, const FadrFrame* frames,
              const FadrWindow* wins, int n_win, const int32_t* want, int n_want) {
    Fadr* f = static_cast<Fadr*>(h);
    f->fold(*call, bufs, frames, wins, n_win, want, n_want);
    return f->n_sats();
}

int fadr_probe(void* h, int prn, int sender, double* out) {
    return static_cast<Fadr*>(h)->probe(prn, sender, out);
}

int fadr_state(void* h, FadrSat* out, int max) {
    return static_cast<Fadr*>(h)->state(out, max);
}
}
