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
        ],
    ),
    (
        "clock",
        "CHORD's clock against GNSS time",
        "Each satellite's broadcast time against CHORD's own, from the trackers' code and carrier; orbit, satellite clock, troposphere and ionosphere are taken out, "
        "and so is the IRIG time code's pull on the sampling clock. The zero holds CHORD's own receive delay, so read the changes, not the level.",
        [
            (
                "clock",
                "Top: the day as each constellation shows it by itself. Second row: each constellation (line) and its single satellites (dots, 5-minute means) from the common clock of the navigation systems. "
                "Third row: every satellite's mean and scatter over the day. Bottom: how much the clock changes between two readings a given time apart; "
                "below 1 s from the GuoWang carriers, with one straight line per second taken out.",
            )
        ],
    ),
    (
        "cn0",
        "Signal over noise on the sky (C/N0 maps)",
        "All satellites of a band on one sky, X and Y apart. Each satellite's own level is taken out before the codes are added, so what remains is the beam. "
        "A map of one code is the same data with every satellite at its own power: it shows what was received, and is sparser. "
        "Noise is the quiet noise of each channel and input, because a satellite in the main beam raises the noise of its whole band. "
        "Range and the satellites' transmit patterns are not taken out, and within a few degrees of the pointing the levels are lower bounds (the 4-bit samples clip).",
        [
            (
                "maps_1176",
                "1176.45 MHz: GPS L5, Galileo E5a, BeiDou B2a. Left the whole sky, middle around the pointing, right the dishes of rows G and H (the other LNA) against rows A to F.",
            ),
            ("maps_1202", "GuoWang, 1202 MHz. The low orbits fill the sky in one day."),
            ("maps_1279", "Galileo E6 at 1278.75 MHz with BeiDou B3I at 1268.52 MHz."),
            ("maps_1575", "1575.42 MHz: GPS L1 C/A and L1C, Galileo E1C, BeiDou B1C."),
            (
                "maps_cs",
                "CentiSpace, 1176 MHz: few satellites, so on larger pixels and compared with the navigation satellites' map of the same band.",
            ),
            (
                "power_health",
                "Health check: how far single satellites are from the map made without them, by distance from the pointing. "
                "Around 1 dB is usual over most of the sky; a code or a day that stands out needs a look.",
            ),
        ],
    ),
    (
        "abs",
        "Phase against the standalone receiver (absolute phase)",
        "The carrier phase of the whole array minus the standalone receiver's, so the standalone antenna's own pattern is in it. "
        "There is no map near 1575 MHz, where the standalone receiver has no code.",
        [
            (
                "abs_gw",
                "GuoWang, 1202 MHz, X above and Y below. Right: X minus the multi-night map of 12-16 to 12-20, and Y minus X.",
            ),
            (
                "abs_band",
                "The navigation satellites, one map per band, X and Y together as the tracker adds them; this day and up to seven days together. The tracks are levelled where they cross, "
                "and that works poorly so far: in a test on a known sky the shape along each track came back to about 5 mm, the level between tracks only to about 34 mm. "
                "So the pattern along a track is real, steps between neighbouring tracks may not be. "
                "The map's mean and its tilt over the sky cannot be measured this way and are taken out.",
            ),
            (
                "phase_health",
                "Health check: single satellites against the map, by distance from the pointing, all bands together.",
            ),
        ],
    ),
    (
        "inputs",
        "Single inputs against the array",
        "Each input's phase and amplitude against the others of its polarisation. What all inputs share is not in it: that part is in the two sections above.",
        [
            (
                "inputs",
                "How much the inputs scatter in phase about the pattern they share, on the sky and by distance from the pointing.",
            ),
            (
                "input_health",
                "Every input by distance from the pointing: amplitude against the median input, and phase about the shared pattern.",
            ),
            (
                "input_beam",
                "Where the main beam of every input points and how wide it is, from the GuoWang satellites that crossed it.",
            ),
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
    absent += [
        ("Power of %s, so it is in no map" % n[7:], r)
        for n, r in why.items()
        if n.startswith("reduce_")
    ]
    miss = "".join(
        "<li><b>%s</b> %s.</li>" % (E_(c), E_(r.rstrip("."))) for c, r in absent
    )
    miss = miss or "<li>Nothing is missing.</li>"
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
