"""Step 3: shot map + xG flow chart -> report/output/*.png (200 dpi)

    python report/charts.py

Both charts exclude the penalty shootout (period 5).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from mplsoccer import Pitch  # noqa: E402

from load_match import SHOOTOUT_PERIOD, load  # noqa: E402
from team_stats import team_stats  # noqa: E402

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
DOCS_DIR = Path(__file__).resolve().parents[1] / "docs" / "images" / "report"  # README copies
DPI = 200
DOCS_DPI = 150


def save(fig, name: str) -> None:
    """Save a chart twice: full quality (200 dpi) in report/output/, lighter (150 dpi) for the README."""
    for folder, dpi in ((OUTPUT_DIR, DPI), (DOCS_DIR, DOCS_DPI)):
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / name
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        print(f"Saved {path} ({path.stat().st_size // 1024} KB, {dpi} dpi)")
    plt.close(fig)

# ── Theme ────────────────────────────────────────────────────────────────────
BG = "#0A1628"
TEXT = "white"
MUTED = "#8A9BB8"          # secondary text and pitch lines
ARGENTINA = "#75AADB"
# The requested France blue #1F3A93 has only 1.8:1 contrast on the background
# (charts need >= 3:1 to be readable). #4A6FE3 is the same royal blue, lighter: 4.0:1,
# and still clearly darker than Argentina's sky blue.
FRANCE = "#4A6FE3"

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": MUTED, "font.size": 11,
})

# ── Time helpers ─────────────────────────────────────────────────────────────
# StatsBomb's `minute` restarts at 45 / 90 / 105 for each new period, even though
# the first half ran past 45 (stoppage time). Plotting raw minutes would make the
# lines go backwards, so we convert to elapsed playing time instead.
PERIOD_START = {1: 0, 2: 45, 3: 90, 4: 105}
PERIOD_END = {1: 45, 2: 90, 3: 105, 4: 120}


def match_clock(minute: int, period: int) -> str:
    """Broadcast-style minute: StatsBomb minute 22 -> "23'", stoppage -> "45+3'"."""
    shown = minute + 1  # minute 22 (22:00-22:59) is the 23rd minute
    end = PERIOD_END[period]
    return f"{end}+{shown - end}'" if shown > end else f"{shown}'"


def add_elapsed(ev: pd.DataFrame) -> tuple[pd.DataFrame, dict[int, float]]:
    """Add column 'elapsed' (minutes of play since kick-off). Also return each period's offset."""
    secs_in_period = ev["minute"] * 60 + ev["second"] - ev["period"].map(PERIOD_START) * 60
    length = secs_in_period.groupby(ev["period"]).max()          # real length incl. stoppage
    offset = (length.cumsum() - length).to_dict()                # start of each period
    elapsed = (ev["period"].map(offset) + secs_in_period) / 60
    return ev.assign(elapsed=elapsed), {p: o / 60 for p, o in offset.items()} | {"end": length.sum() / 60}


# ── Chart 1: shot map ────────────────────────────────────────────────────────
def xg_size(xg):
    """Marker area proportional to xG (so a 0.6 xG chance is 2x a 0.3 one), plus a floor."""
    return 40 + 1200 * xg


SHOT_ALPHA = 0.85  # slightly see-through so overlapping shots stay visible


def shot_map(match: dict, shots: pd.DataFrame, stats: pd.DataFrame, labels: dict):
    home, away = match["home_team"], match["away_team"]
    colors = {home: ARGENTINA, away: FRANCE}

    pitch = Pitch(pitch_type="statsbomb", pitch_color=BG, line_color=MUTED, linewidth=1.2)
    fig, ax = pitch.draw(figsize=(13, 9))

    for team, color in colors.items():
        s = shots[shots["team"] == team]
        x = s["location"].map(lambda loc: loc[0])
        y = s["location"].map(lambda loc: loc[1])
        # StatsBomb draws every team attacking left-to-right. Argentina keeps that;
        # France is mirrored (rotate 180 degrees) so it attacks right-to-left.
        if team == away:
            x, y = 120 - x, 80 - y
        goal = s["shot_outcome"] == "Goal"
        pitch.scatter(x[~goal], y[~goal], s=xg_size(s.loc[~goal, "shot_statsbomb_xg"]), ax=ax,
                      color=color, alpha=SHOT_ALPHA, edgecolors=BG, linewidths=0.8, zorder=3)
        pitch.scatter(x[goal], y[goal], s=xg_size(s.loc[goal, "shot_statsbomb_xg"]) * 1.6, ax=ax,
                      marker="*", color=color, edgecolors=TEXT, linewidths=1.2, zorder=4)

        # Label each goal with scorer and minute. Goals from the same spot (e.g. two
        # penalties) share one label, otherwise the stars sit exactly on top of each other.
        g = s[goal].assign(px=x[goal].round(), py=y[goal].round())
        for (px, py), grp in g.groupby(["px", "py"], sort=False):
            names = grp["player"].map(lambda p: labels.get(p, p)).unique()
            pen = " (pen)" if (grp["shot_type"] == "Penalty").all() else ""
            mins = ", ".join(match_clock(m, p) for m, p in zip(grp["minute"], grp["period"]))
            ax.annotate(f"{' / '.join(names)}{pen} {mins}", (px, py), xytext=(0, -20),
                        textcoords="offset points", ha="center", va="top", fontsize=9.5,
                        color=TEXT, fontweight="bold", zorder=5)

    # Two legends, built from the exact same styles as the markers above:
    # what the colours/shapes mean, and what the marker sizes mean.
    handles = []
    for team, color in colors.items():
        handles.append(Line2D([], [], ls="", marker="o", ms=11, color=color, alpha=SHOT_ALPHA,
                              mec=BG, label=f"{team}: shot"))
        handles.append(Line2D([], [], ls="", marker="*", ms=17, color=color, mec=TEXT,
                              label=f"{team}: goal"))
    leg = ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, -0.045), ncol=4,
                    frameon=False, labelcolor=TEXT, fontsize=10.5, handletextpad=0.3)
    ax.add_artist(leg)  # keep it when the second legend is added
    sizes = [Line2D([], [], ls="", marker="o", ms=xg_size(v) ** 0.5, color=MUTED, alpha=SHOT_ALPHA,
                    label=f"xG {v}") for v in (0.05, 0.3, 0.7)]  # legend size (pt) = sqrt(area)
    ax.legend(handles=sizes, loc="upper right", bbox_to_anchor=(1.0, -0.03), ncol=3, frameon=False,
              labelcolor=TEXT, fontsize=10.5, handletextpad=0.6, columnspacing=1.8, borderpad=0.8)

    ax.text(118, 82.5, f"{home} attack →", ha="right", va="top", color=ARGENTINA, fontsize=12)
    ax.text(2, 82.5, f"← {away} attack", ha="left", va="top", color=FRANCE, fontsize=12)

    st = stats
    fig.suptitle(f"{home} {match['home_score']}–{match['away_score']} {away}  ·  "
                 f"World Cup final 2022  ·  Shot map", fontsize=18, fontweight="bold", y=0.97)
    ax.set_title(f"{home}: {st.at['shots', home]} shots, {st.at['xg', home]:.2f} xG    |    "
                 f"{away}: {st.at['shots', away]} shots, {st.at['xg', away]:.2f} xG    "
                 f"(incl. extra time, excl. shootout; marker size = xG)",
                 fontsize=11, color=MUTED, pad=22)
    return fig


# ── Chart 2: xG flow ─────────────────────────────────────────────────────────
def xg_flow(match: dict, shots: pd.DataFrame, events: pd.DataFrame, labels: dict):
    home, away = match["home_team"], match["away_team"]
    colors = {home: ARGENTINA, away: FRANCE}
    _, offsets = add_elapsed(events[events["period"] != SHOOTOUT_PERIOD])
    end = offsets.pop("end")
    shots = shots.sort_values("elapsed")

    fig, ax = plt.subplots(figsize=(14, 7))
    top = 0
    for team, color in colors.items():
        s = shots[shots["team"] == team]
        cum = s["shot_statsbomb_xg"].cumsum()
        # A step line: flat between shots, jumping up by each shot's xG.
        xs = [0, *s["elapsed"], end]
        ys = [0, *cum, cum.iloc[-1]]
        ax.step(xs, ys, where="post", color=color, lw=2.6, label=f"{team}  {cum.iloc[-1]:.2f} xG")
        top = max(top, cum.iloc[-1])

        # Goal markers on the line, labelled "Scorer (pen) 23'".
        goals = s[s["shot_outcome"] == "Goal"]
        prev = None
        for _, g in goals.iterrows():
            y = cum.loc[g.name]
            ax.scatter(g["elapsed"], y, s=140, color=color, edgecolor=TEXT, linewidth=1.5, zorder=5)
            pen = " (pen)" if g["shot_type"] == "Penalty" else ""
            text = f"{labels.get(g['player'], g['player'])}{pen} {match_clock(g['minute'], g['period'])}"
            # Default: Argentina labels above-left of the point, France below-right.
            # A goal within 5 minutes of the team's previous goal (Mbappé 80' and 81')
            # flips to the diagonally opposite corner, so the two labels can't collide.
            above = team == home
            if prev is not None and g["elapsed"] - prev < 5:
                above = not above
            prev = g["elapsed"]
            ax.annotate(text, (g["elapsed"], y), xytext=(-8 if above else 8, 10 if above else -10),
                        textcoords="offset points", ha="right" if above else "left",
                        va="bottom" if above else "top", fontsize=10.5, color=TEXT,
                        fontweight="bold")

    # Period boundaries and broadcast-style tick labels.
    names = {2: "Half-time", 3: "Full time 90'", 4: "ET half-time"}
    for p, x in offsets.items():
        if p in names:
            ax.axvline(x, color=MUTED, ls="--", lw=0.8, alpha=0.6)
            ax.text(x, top * 1.18, names[p], ha="center", va="bottom", color=MUTED, fontsize=9)
    ticks, ticklabels = [], []
    for p, x0 in offsets.items():
        for m in range(PERIOD_START[p], PERIOD_END[p], 15):
            ticks.append(x0 + (m - PERIOD_START[p]))
            ticklabels.append(f"{m}'")
    ticks.append(end)
    ticklabels.append("120'+")
    ax.set_xticks(ticks, ticklabels)

    ax.set_xlim(0, end + 1)
    ax.set_ylim(0, top * 1.25)
    ax.set_xlabel("Match time (incl. stoppage and extra time; shootout excluded)", color=MUTED)
    ax.set_ylabel("Cumulative xG")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color=MUTED, alpha=0.15)
    ax.legend(loc="upper left", frameon=False, labelcolor=TEXT, fontsize=12)
    ax.set_title(f"{home} {match['home_score']}–{match['away_score']} {away}  ·  "
                 f"World Cup final 2022  ·  xG flow", fontsize=18, fontweight="bold", pad=28, loc="left")
    return fig


def main() -> None:
    match, events, labels = load()
    ev = events[events["period"] != SHOOTOUT_PERIOD]
    ev, _ = add_elapsed(ev)
    shots = ev[ev["type"] == "Shot"]
    stats = team_stats(match, events)

    save(shot_map(match, shots, stats, labels), "shot_map.png")
    save(xg_flow(match, shots, events, labels), "xg_flow.png")


if __name__ == "__main__":
    main()
