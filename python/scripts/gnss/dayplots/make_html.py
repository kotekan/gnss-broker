"""The pages of gnss_day_plots.py: a day's page from the figures in its directory, and the list of days. Static files only
(no script, no request to another host). Standard library only.

Each figure has a fixed caption here; <figure>.txt beside it, written by its script, holds the day's numbers and follows
the caption. A figure that is not there is listed under "Not on this page" with the reason."""

import html
import os
import struct
import time

HERE = os.path.dirname(os.path.abspath(__file__))
# (section id, section title, section note, [(figure, caption)])
SECTIONS = [
    (
        "projection",
        "Satellite projection",
        "What is left in the visibilities after the tracked satellites are projected out, for the night 00:05 to 14:30 UTC. "
        "Each night has half of the channels, the other half the next night.",
        [
            (
                "projection_waterfall",
                "Residual against UTC and frequency, projected channels of all eight nodes.",
            ),
            (
                "projection_spectrum",
                "Residual against frequency: median and 90th percentile of the projected channels, with the reference bands.",
            ),
            ("projection_nodes", "The same waterfall for each GPU node."),
        ],
    ),
    (
        "clock",
        "Clock",
        "CHORD's time base from the carrier phase common to all GuoWang satellites in each 10.5-ms record: changes only, no absolute offset.",
        [
            (
                "time_error",
                "Time error of each 10.5-ms record, the time-code model and what is left after it.",
            )
        ],
    ),
    (
        "abs",
        "Array against the standalone receiver (absolute phase)",
        "The carrier phase of the array sum minus the standalone receiver's, so the standalone antenna's own pattern is in it. "
        "GuoWang and the MEO satellites are kept on separate maps, because the MEO maps are not levelled well enough yet (see below them). "
        "There is no map near 1575 MHz, where the standalone receiver has no code.",
        [
            (
                "abs_gw_1202",
                "GuoWang, 1202 MHz: the phase, the day's departure from the multi-night map of 12-16 to 12-20, and the samples per pixel; whole sky above, around the pointing below.",
            ),
            (
                "abs_band",
                "All MEO satellites of a band on one map, for this day and for up to seven days together. The tracks are levelled where they cross, "
                "and that works poorly: in a test on a known sky the shape along each track came back to about 5 mm, the level between tracks only to about 34 mm. "
                "So the pattern along a track is real, steps between neighbouring tracks may not be. "
                "The map's mean and its tilt over the sky cannot be measured this way and are taken out.",
            ),
        ],
    ),
    (
        "band",
        "All systems in a band (combined power maps)",
        "Every MEO satellite of a band on one sky, for the median X and the median Y input. One level per satellite and signal is solved together with a coarse beam, "
        "so the map reads as the band's median satellite. The noise is the quiet noise of each channel and input (the running median over one hour each side), "
        "because a satellite in the main beam raises the noise of its whole band. Faint pixels taken while the noise was more than 3 dB over quiet are left out. "
        "Not applied: range and the satellites' transmit patterns. Levels within a few degrees of the pointing are lower bounds: at close passes the F-engine's 4-bit samples clip.",
        [
            ("band_1176", "1176.45 MHz: GPS L5, Galileo E5a, BeiDou B2a."),
            ("band_1279", "Galileo E6 at 1278.75 MHz with BeiDou B3I at 1268.52 MHz."),
            ("band_1575", "1575.42 MHz: GPS L1 C/A and L1C, Galileo E1C, BeiDou B1C."),
        ],
    ),
    (
        "cn0",
        "Signal over noise (C/N0 maps)",
        "Signal over quiet noise per channel and input, per 0.23° pixel, all satellites of a code added.",
        [
            ("cn0_gal_e5a", "1176 MHz: Galileo E5a."),
            ("cn0_gps_l5", "1176 MHz: GPS L5."),
            ("cn0_gal_e6", "1278.75 MHz: Galileo E6."),
            ("cn0_gal_e1c", "1575 MHz: Galileo E1C."),
            ("cn0_gw_1202", "GuoWang, 1202 MHz."),
            ("cn0_cs_1176", "CentiSpace, 1176 MHz."),
        ],
    ),
    (
        "cplx",
        "Inputs against the array sum (element complex maps)",
        "Each input's amplitude and phase against the array's X sum. The phase all inputs share is not in these maps: that part is the section “Array against the standalone receiver”. "
        "The MEO maps are summed over each code's channels.",
        [
            ("cplx_gal_e5a", "1176 MHz: Galileo E5a."),
            ("cplx_gps_l5", "1176 MHz: GPS L5."),
            ("cplx_gal_e6", "1278.75 MHz: Galileo E6."),
            ("cplx_gw_1202", "GuoWang, 1202 MHz."),
            ("cplx_cs_1176", "CentiSpace, 1176 MHz."),
        ],
    ),
]
E_ = html.escape


def png_size(p):
    with open(p, "rb") as f:
        h = f.read(24)
    return struct.unpack(">II", h[16:24]) if h[:8] == b"\x89PNG\r\n\x1a\n" else (0, 0)


def page(title, body, css):
    return (
        '<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        '<title>%s</title>\n<link rel="stylesheet" href="%s">\n</head>\n<body>\n<div class="wrap">\n%s\n</div>\n</body>\n</html>\n'
        % (E_(title), css, body)
    )


def day_page(site, d, day, pointing, why):
    """d/index.html from the figures in d. why: {figure: the reason it is not there}."""
    iso = "%s-%s-%s" % (day[:4], day[4:6], day[6:])
    with (
        open(os.path.join(HERE, "page_style.css")) as f,
        open(os.path.join(site, "style.css"), "w") as g,
    ):
        g.write(f.read())
    nav, secs, absent = [], [], []
    for sid, title, note, figs in SECTIONS:
        have = [(n, c) for n, c in figs if os.path.exists(os.path.join(d, n + ".png"))]
        absent += [
            (c, why.get(n) or "not there when the page was made")
            for n, c in figs
            if (n, c) not in have
        ]
        if not have:
            continue
        nav.append('<li><a href="#%s">%s</a></li>' % (sid, E_(title.split(" (")[0])))
        out = [
            '<section id="%s">' % sid,
            '<div class="sec-head"><h2>%s</h2></div>' % E_(title),
            '<p class="sec-note">%s</p>' % E_(note),
        ]
        for n, cap in have:
            fn = n + ".png"
            w, h = png_size(os.path.join(d, fn))
            try:
                with open(os.path.join(d, fn + ".txt")) as f:
                    nums = "<p>%s</p>" % E_(f.read().strip())
            except OSError:
                nums = ""
            out.append(
                '<figure><div class="plate"><a href="%s"><img src="%s" width="%d" height="%d"%s alt="%s"></a></div><figcaption><p>%s</p>%s</figcaption></figure>'
                % (
                    fn,
                    fn,
                    w,
                    h,
                    ' loading="lazy"' if secs else "",
                    E_(cap),
                    E_(cap),
                    nums,
                )
            )
        secs.append("\n".join(out + ["</section>"]))
    miss = "".join(
        "<li><b>%s</b> %s.</li>" % (E_(c), E_(r.rstrip("."))) for c, r in absent
    )
    miss += "<li><b>Clock against GPS and Galileo time, per second:</b> not made daily yet.</li>"
    nav.append('<li><a href="#missing">Not on this page</a></li>')
    body = "\n".join(
        [
            '<header><div class="kicker">CHORD GNSS · daily plots</div>',
            '<h1>Day <span class="day">%s</span></h1>' % iso,
            '<p class="lead">Made automatically from the day\'s reduced data. Click a figure for its full size.</p>',
            '<ul class="facts"><li><b>UTC day</b> %s</li><li><b>Pointing</b> %s</li><li><b>Made</b> %s</li><li><a href="../index.html">all days</a></li></ul></header>'
            % (iso, E_(pointing), time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())),
            '<nav aria-label="Sections"><ul>%s</ul></nav>' % "".join(nav),
        ]
        + secs
        + [
            '<section id="missing"><div class="sec-head"><h2>Not on this page</h2></div><ul class="missing">%s</ul></section>'
            % miss,
            "<footer>gnss_day_plots.py · copy on cs00: plots/all_%s.tar</footer>" % day,
        ]
    )
    with open(os.path.join(d, "index.html"), "w") as f:
        f.write(page("CHORD GNSS %s" % iso, body, "../style.css"))


def index(site):
    """site/index.html: the days that have a page, newest first."""
    days = sorted(
        (
            x
            for x in os.listdir(site)
            if x.isdigit()
            and len(x) == 8
            and os.path.exists(os.path.join(site, x, "index.html"))
        ),
        reverse=True,
    )
    items = "".join(
        '<li><a href="%s/index.html">%s-%s-%s</a></li>' % (x, x[:4], x[4:6], x[6:])
        for x in days
    )
    top = (
        '<header><div class="kicker">CHORD GNSS · daily plots</div><h1>Days</h1><p class="lead">One page per UTC day, newest first.</p></header>'
        '<section><ul class="days">%s</ul></section>' % items
    )
    with open(os.path.join(site, "index.html"), "w") as f:
        f.write(page("CHORD GNSS daily plots", top, "style.css"))
