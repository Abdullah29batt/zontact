"""Team colours per match, adjusted so they are readable on the dark background.

Each team has a primary and a secondary kit colour. For a match we:
  1. make every candidate readable: raise its lightness (same hue) until it has
     at least MIN_CONTRAST against the #0A1628 background;
  2. pick the first pair (home primary/away primary, then the secondaries) whose
     colours are clearly different (CIE Lab distance >= MIN_DISTANCE);
  3. if no kit pair works (e.g. two all-red teams), fall back to a fixed readable pair.
"""
from __future__ import annotations

import colorsys

BG = "#0A1628"
MIN_CONTRAST = 3.5   # WCAG asks >= 3:1 for chart elements; a little margin
MIN_DISTANCE = 25.0  # CIE76 delta-E; ~25+ is easy to tell apart at a glance
FALLBACK = ("#75AADB", "#F28E2B")  # light blue vs orange: readable and colour-blind friendly
DEFAULT = ("#B0BEC5", "#FFFFFF")   # any team not in the table

# (primary, secondary) kit colours of the 32 teams at the 2022 World Cup.
TEAM_COLORS = {
    "Argentina": ("#75AADB", "#FFFFFF"),
    "Australia": ("#FFCD00", "#00843D"),
    "Belgium": ("#E30613", "#FDDA24"),
    "Brazil": ("#FFDF00", "#1E5BC6"),
    "Cameroon": ("#007A5E", "#FCD116"),
    "Canada": ("#D80621", "#FFFFFF"),
    "Costa Rica": ("#CE1126", "#FFFFFF"),
    "Croatia": ("#E21B1B", "#FFFFFF"),
    "Denmark": ("#C8102E", "#FFFFFF"),
    "Ecuador": ("#FFD100", "#034EA2"),
    "England": ("#FFFFFF", "#CF142B"),
    "France": ("#1F3A93", "#FFFFFF"),
    "Germany": ("#FFFFFF", "#DD0000"),
    "Ghana": ("#FFFFFF", "#FCD116"),
    "Iran": ("#FFFFFF", "#DA0000"),
    "Japan": ("#1F3C88", "#FFFFFF"),
    "Mexico": ("#006847", "#FFFFFF"),
    "Morocco": ("#C1272D", "#006233"),
    "Netherlands": ("#FF6200", "#21468B"),
    "Poland": ("#FFFFFF", "#DC143C"),
    "Portugal": ("#DA291C", "#046A38"),
    "Qatar": ("#8A1538", "#FFFFFF"),
    "Saudi Arabia": ("#006C35", "#FFFFFF"),
    "Senegal": ("#FFFFFF", "#00853F"),
    "Serbia": ("#C6363C", "#FFFFFF"),
    "South Korea": ("#CD2E3A", "#FFFFFF"),
    "Spain": ("#C60B1E", "#FFC400"),
    "Switzerland": ("#D52B1E", "#FFFFFF"),
    "Tunisia": ("#E70013", "#FFFFFF"),
    "United States": ("#FFFFFF", "#B31942"),
    "Uruguay": ("#7BAFD4", "#FFFFFF"),
    "Wales": ("#C8102E", "#00B140"),
}


# ── Colour maths ─────────────────────────────────────────────────────────────
def _rgb(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


def _hex(rgb) -> str:
    return "#" + "".join(f"{round(max(0, min(1, c)) * 255):02X}" for c in rgb)


def _linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def luminance(hex_color: str) -> float:
    r, g, b = (_linear(c) for c in _rgb(hex_color))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a: str, b: str = BG) -> float:
    """WCAG contrast ratio, 1 (none) to 21 (black on white)."""
    la, lb = sorted((luminance(a), luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def _lab(hex_color: str) -> tuple[float, float, float]:
    r, g, b = (_linear(c) for c in _rgb(hex_color))
    x = (0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    z = (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883
    f = lambda t: t ** (1 / 3) if t > 0.008856 else 7.787 * t + 16 / 116  # noqa: E731
    fx, fy, fz = f(x), f(y), f(z)
    return 116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)


def distance(a: str, b: str) -> float:
    """CIE76 delta-E: how different two colours look (0 = identical)."""
    return sum((p - q) ** 2 for p, q in zip(_lab(a), _lab(b))) ** 0.5


def readable(hex_color: str) -> str:
    """Raise lightness (keeping hue and saturation) until the colour has MIN_CONTRAST on BG."""
    h, l, s = colorsys.rgb_to_hls(*_rgb(hex_color))
    while contrast(_hex(colorsys.hls_to_rgb(h, l, s))) < MIN_CONTRAST and l < 1:
        l = min(1.0, l + 0.01)
    return _hex(colorsys.hls_to_rgb(h, l, s))


def text_color_on(hex_color: str) -> str:
    """Dark or white text, whichever reads better on top of this colour."""
    return BG if contrast(hex_color, "#FFFFFF") < contrast(hex_color, BG) else "#FFFFFF"


# ── Per-match choice ─────────────────────────────────────────────────────────
def match_colors(home: str, away: str) -> dict[str, str]:
    """{team: colour} for this match, readable on BG and clearly different from each other."""
    hp, hs = (readable(c) for c in TEAM_COLORS.get(home, DEFAULT))
    ap, as_ = (readable(c) for c in TEAM_COLORS.get(away, DEFAULT))
    for h, a in ((hp, ap), (hp, as_), (hs, ap), (hs, as_)):
        if distance(h, a) >= MIN_DISTANCE:
            return {home: h, away: a}
    return {home: FALLBACK[0], away: FALLBACK[1]}


if __name__ == "__main__":
    # Quick check: print the colours chosen for every pairing in the index.
    from load_match import load_index

    for m in load_index(download=False):
        c = match_colors(m["home_team"], m["away_team"])
        h, a = c[m["home_team"]], c[m["away_team"]]
        print(f"{m['home_team']:>14} {h} ({contrast(h):.1f})  v  {a} ({contrast(a):.1f}) {m['away_team']:<14}"
              f" dE={distance(h, a):5.1f}")
