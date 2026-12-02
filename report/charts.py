"""Shot map + xG flow for any match, and the shared dark theme.

    python report/charts.py            # the final -> report/output/*.png (200 dpi)
    python report/charts.py 3869486    # any match id

Both charts exclude the penalty shootout (period 5).
Every chart function takes (match, events, labels, colors) and returns a figure,
so the scripts and the Streamlit app draw exactly the same thing.
"""
from __future__ import annotations

import io
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402
from mplsoccer import Pitch  # noqa: E402

from colors import BG, match_colors  # noqa: E402
from load_match import SHOOTOUT_PERIOD, final_match_id, load  # noqa: E402

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
DOCS_DIR = Path(__file__).resolve().parents[1] / "docs" / "images" / "report"  # README copies
DPI = 200
DOCS_DPI = 150

# ── Theme ────────────────────────────────────────────────────────────────────
TEXT = "white"
MUTED = "#8A9BB8"  # secondary text and pitch lines
CARD_RED = "#E5484D"

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": MUTED, "font.size": 11,
})


def output_dir(match_id: int) -> Path:
    """The final's charts go in report/output/ (they're in the README); others in output/<id>/."""
    return OUTPUT_DIR if match_id == final_match_id() else OUTPUT_DIR / str(match_id)


def save(fig, name: str, match_id: int) -> None:
    """Save a chart at 200 dpi (+ a 150 dpi copy in docs/ for the final, used by the README)."""
    is_final = match_id == final_match_id()
    targets = [(output_dir(match_id), DPI)] + ([(DOCS_DIR, DOCS_DPI)] if is_final else [])
    for folder, dpi in targets:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / name
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        print(f"Saved {path} ({path.stat().st_size // 1024} KB, {dpi} dpi)")
    plt.close(fig)


def to_png(fig, dpi: int = 110) -> bytes:
    """Render a figure to PNG bytes (used by the app, which caches the bytes)."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def title_line(match: dict, what: str) -> str:
    return (f"{match['home_team']} {match['home_score']}–{match['away_score']} {match['away_team']}  ·  "
            f"{match['stage']}  ·  {what}")


# ── Time helpers ─────────────────────────────────────────────────────────────
# StatsBomb's `minute` restarts at 45 / 90 / 105 for each new period, even though
# a half usually runs past 45 (stoppage time). Plotting raw minutes would make
# lines go backwards, so we convert to elapsed playing time instead.
PERIOD_START = {1: 0, 2: 45, 3: 90, 4: 105}
PERIOD_END = {1: 45, 2: 90, 3: 105, 4: 120}


def match_clock(minute: int, period: int) -> str:
    """Broadcast-style minute: StatsBomb minute 22 -> "23'", stoppage -> "45+3'"."""
    shown = minute + 1  # minute 22 (22:00-22:59) is the 23rd minute
    end = PERIOD_END.get(period, 120)
    return f"{end}+{shown - end}'" if shown > end else f"{shown}'"


def add_elapsed(ev: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Add column 'elapsed' (minutes of play since kick-off). Also return each period's offset + 'end'."""
    ev = ev[ev["period"] != SHOOTOUT_PERIOD]
    secs_in_period = ev["minute"] * 60 + ev["second"] - ev["period"].map(PERIOD_START) * 60
    length = secs_in_period.groupby(ev["period"]).max()          # real length incl. stoppage
    offset = (length.cumsum() - length).to_dict()                # start of each period
    elapsed = (ev["period"].map(offset) + secs_in_period) / 60
    return ev.assign(elapsed=elapsed), {p: o / 60 for p, o in offset.items()} | {"end": length.sum() / 60}


def red_cards(events: pd.DataFrame) -> pd.DataFrame:
    """Red cards (straight red or second yellow) in periods 1-4: team, player, minute, period."""
    ev = events[events["period"] != SHOOTOUT_PERIOD]
    mask = pd.Series(False, index=ev.index)
    for col in ("foul_committed_card", "bad_behaviour_card"):
        if col in ev:
            mask |= ev[col].isin(["Red Card", "Second Yellow"])
    return ev[mask]


# ── Chart 1: shot map ────────────────────────────────────────────────────────
SHOT_ALPHA = 0.85  # slightly see-through so overlapping shots stay visible
CLUSTER_DIST = 15   # goals closer than this (pitch units, ~yards) count as one cluster
MAX_LABELLED = 3    # a cluster with more goals than this gets numbers + a key beside the pitch
ANGLES = (-90, 90, 0, 180, -45, -135, 45, 135)  # below, above, right, left, then diagonals


def xg_size(xg):
    """Marker area proportional to xG (so a 0.6 xG chance is 2x a 0.3 one), plus a floor."""
    return 40 + 1200 * xg


@dataclass
class GoalLabel:
    team: str
    x: float      # pitch coordinates of the star
    y: float
    text: str     # "Giroud 27'" or "Mbappé (pen) 80', 118'"
    area: float   # star marker area in points², to keep labels off the star


def _clusters(items: list[GoalLabel]) -> list[list[GoalLabel]]:
    """Group goals that are within CLUSTER_DIST of each other (chains count: A-B-C)."""
    groups: list[list[GoalLabel]] = []
    for it in items:
        near = [g for g in groups if any(math.dist((it.x, it.y), (o.x, o.y)) < CLUSTER_DIST for o in g)]
        merged = [it] + [o for g in near for o in g]
        groups = [g for g in groups if g not in near] + [merged]
    return groups


def _place(ax, items: list[tuple[GoalLabel, str]], taken: list[Bbox], bounds: Bbox,
           radii: tuple[int, ...], fontsize: float) -> None:
    """Put each text at the first spot around its star that overlaps nothing already placed.

    Candidate spots are tried ring by ring (radii in points) in the order of ANGLES.
    Sizes are measured with the real renderer, so the check is exact, not estimated.
    A thin leader line connects each label to its star.
    """
    renderer = ax.figure.canvas.get_renderer()
    for it, text in items:
        style = dict(ha="center", va="center", fontsize=fontsize, color=TEXT, fontweight="bold", zorder=6)
        choice, fallback = None, None
        for r in radii:
            for ang in ANGLES:
                offset = (r * math.cos(math.radians(ang)), r * math.sin(math.radians(ang)))
                probe = ax.annotate(text, (it.x, it.y), xytext=offset, textcoords="offset points", **style)
                box = probe.get_window_extent(renderer).padded(3)
                probe.remove()
                fallback = fallback or (offset, box)
                inside = (bounds.x0 <= box.x0 and box.x1 <= bounds.x1
                          and bounds.y0 <= box.y0 and box.y1 <= bounds.y1)
                if inside and not any(box.overlaps(t) for t in taken):
                    choice = (offset, box)
                    break
            if choice:
                break
        offset, box = choice or fallback
        ax.annotate(text, (it.x, it.y), xytext=offset, textcoords="offset points", **style,
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8, shrinkA=0,
                                    shrinkB=math.sqrt(it.area) / 2))
        taken.append(box)


def label_goals(ax, items: list[GoalLabel], home: str, colors: dict,
                shots: list[tuple[float, float, float]] = ()) -> None:
    """Label every goal without overlaps.

    A team whose goals form a cluster of more than MAX_LABELLED gets small numbers on
    the pitch and a key beside it ("1  Giroud 27'"); otherwise each star gets its own
    label, placed where it doesn't collide with other labels, goals or shots.
    `shots` = (x, y, marker area) of the other shots, also kept clear of labels.
    """
    if not items:
        return
    # The pitch has a fixed aspect ratio, which matplotlib only applies when drawing.
    # Apply it now, so the pixel positions measured below match the saved image.
    ax.apply_aspect()
    to_px = ax.transData.transform
    dpi = ax.figure.dpi
    # Every star and shot marker is an obstacle, so no label is drawn over one.
    taken = []
    for x, y, area in [(it.x, it.y, it.area) for it in items] + list(shots):
        cx, cy = to_px((x, y))
        r = math.sqrt(area) / 2 * dpi / 72
        taken.append(Bbox.from_extents(cx - r, cy - r, cx + r, cy + r))
    (x0, y0), (x1, y1) = to_px((0, 0)), to_px((120, 80))
    bounds = Bbox.from_extents(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))

    for team in dict.fromkeys(it.team for it in items):
        team_items = [it for it in items if it.team == team]
        if max(len(c) for c in _clusters(team_items)) > MAX_LABELLED:
            # Numbers on the pitch (in time order) + a key beside the pitch on this team's attacking end.
            _place(ax, [(it, str(i)) for i, it in enumerate(team_items, 1)], taken, bounds, (11, 17, 24, 32), 10)
            right = team == home  # the home team attacks right, the away team left
            kx, ha = (123, "left") if right else (-3, "right")
            ax.text(kx, 24, f"{team} goals", ha=ha, va="center", color=colors[team], fontsize=11,
                    fontweight="bold", clip_on=False)
            for i, it in enumerate(team_items, 1):
                ax.text(kx, 24 + 3.4 * i, f"{i}  {it.text}" if right else f"{it.text}  {i}", ha=ha, va="center",
                        color=TEXT, fontsize=10, clip_on=False)
        else:
            _place(ax, [(it, it.text) for it in team_items], taken, bounds, (16, 26, 38, 52), 9.5)


def shot_map(match: dict, events: pd.DataFrame, labels: dict, colors: dict):
    home, away = match["home_team"], match["away_team"]
    shots = events[(events["type"] == "Shot") & (events["period"] != SHOOTOUT_PERIOD)]

    pitch = Pitch(pitch_type="statsbomb", pitch_color=BG, line_color=MUTED, linewidth=1.2)
    fig, ax = pitch.draw(figsize=(13, 9))

    goal_items: list[GoalLabel] = []
    other_shots: list[tuple[float, float, float]] = []
    for team in (home, away):
        color = colors[team]
        s = shots[shots["team"] == team]
        if s.empty:
            continue
        x = s["location"].map(lambda loc: loc[0])
        y = s["location"].map(lambda loc: loc[1])
        # StatsBomb draws every team attacking left-to-right. The home team keeps that;
        # the away team is mirrored (rotate 180 degrees) so it attacks right-to-left.
        if team == away:
            x, y = 120 - x, 80 - y
        goal = s["shot_outcome"] == "Goal"
        pitch.scatter(x[~goal], y[~goal], s=xg_size(s.loc[~goal, "shot_statsbomb_xg"]), ax=ax,
                      color=color, alpha=SHOT_ALPHA, edgecolors=BG, linewidths=0.8, zorder=3)
        other_shots += list(zip(x[~goal], y[~goal], xg_size(s.loc[~goal, "shot_statsbomb_xg"])))
        star_sizes = xg_size(s.loc[goal, "shot_statsbomb_xg"]) * 1.6
        pitch.scatter(x[goal], y[goal], s=star_sizes, ax=ax,
                      marker="*", color=color, edgecolors=TEXT, linewidths=1.2, zorder=4)

        # One label per goal spot: goals from the same spot (e.g. two penalties) share a label,
        # otherwise the stars sit exactly on top of each other.
        g = s[goal].assign(px=x[goal], py=y[goal], area=star_sizes).sort_values("index")
        g["spot"] = list(zip(g["px"].round(), g["py"].round()))
        for _, grp in g.groupby("spot", sort=False):
            names = grp["player"].map(lambda p: labels.get(p, p)).unique()
            pen = " (pen)" if (grp["shot_type"] == "Penalty").all() else ""
            mins = ", ".join(match_clock(m, p) for m, p in zip(grp["minute"], grp["period"]))
            goal_items.append(GoalLabel(team, float(grp["px"].iloc[0]), float(grp["py"].iloc[0]),
                                        f"{' / '.join(names)}{pen} {mins}", float(grp["area"].max())))

    label_goals(ax, goal_items, home, colors, other_shots)

    # Two legends, built from the exact same styles as the markers above:
    # what the colours/shapes mean, and what the marker sizes mean.
    handles = []
    for team in (home, away):
        handles.append(Line2D([], [], ls="", marker="o", ms=11, color=colors[team], alpha=SHOT_ALPHA,
                              mec=BG, label=f"{team}: shot"))
        handles.append(Line2D([], [], ls="", marker="*", ms=17, color=colors[team], mec=TEXT,
                              label=f"{team}: goal"))
    leg = ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, -0.045), ncol=4,
                    frameon=False, labelcolor=TEXT, fontsize=10.5, handletextpad=0.3)
    ax.add_artist(leg)  # keep it when the second legend is added
    sizes = [Line2D([], [], ls="", marker="o", ms=xg_size(v) ** 0.5, color=MUTED, alpha=SHOT_ALPHA,
                    label=f"xG {v}") for v in (0.05, 0.3, 0.7)]  # legend size (pt) = sqrt(area)
    ax.legend(handles=sizes, loc="upper right", bbox_to_anchor=(1.0, -0.03), ncol=3, frameon=False,
              labelcolor=TEXT, fontsize=10.5, handletextpad=0.6, columnspacing=1.8, borderpad=0.8)

    ax.text(118, 82.5, f"{home} attack →", ha="right", va="top", color=colors[home], fontsize=12)
    ax.text(2, 82.5, f"← {away} attack", ha="left", va="top", color=colors[away], fontsize=12)

    def summary(team):
        s = shots[shots["team"] == team]
        return f"{team}: {len(s)} shots, {s['shot_statsbomb_xg'].sum():.2f} xG"

    extra = "incl. extra time, " if (events["period"] == 3).any() else ""
    fig.suptitle(title_line(match, "Shot map"), fontsize=17, fontweight="bold", y=0.97)
    ax.set_title(f"{summary(home)}    |    {summary(away)}    "
                 f"({extra}excl. shootout; marker size = xG)", fontsize=11, color=MUTED, pad=22)
    return fig


# ── Chart 2: xG flow ─────────────────────────────────────────────────────────
def xg_flow(match: dict, events: pd.DataFrame, labels: dict, colors: dict):
    home, away = match["home_team"], match["away_team"]
    ev, offsets = add_elapsed(events)
    end = offsets.pop("end")
    shots = ev[ev["type"] == "Shot"].sort_values("elapsed")

    fig, ax = plt.subplots(figsize=(14, 7))
    top = max(float(shots.groupby("team")["shot_statsbomb_xg"].sum().max()) if len(shots) else 0.0, 0.5)
    # Own goals: the "Own Goal For" event (team that benefits) has no player; the
    # matching "Own Goal Against" event (same moment, other team) names the scorer.
    og_against = ev[ev["type"] == "Own Goal Against"]
    for team in (home, away):
        color = colors[team]
        s = shots[shots["team"] == team]
        cum = s["shot_statsbomb_xg"].cumsum()
        total = float(cum.iloc[-1]) if len(cum) else 0.0
        # A step line: flat between shots, jumping up by each shot's xG.
        ax.step([0, *s["elapsed"], end], [0, *cum, total], where="post", color=color, lw=2.6,
                label=f"{team}  {total:.2f} xG ({len(s)} shots)")

        # Goals (and own goals scored FOR this team), labelled "Scorer (pen) 23'".
        goals = s[s["shot_outcome"] == "Goal"].assign(kind="goal")
        own = ev[(ev["type"] == "Own Goal For") & (ev["team"] == team)].assign(kind="og")
        prev = None
        for _, g in pd.concat([goals, own]).sort_values("elapsed").iterrows():
            # Height = this team's cumulative xG at that moment (an own goal adds no xG).
            y = cum[s["elapsed"] <= g["elapsed"]].iloc[-1] if (s["elapsed"] <= g["elapsed"]).any() else 0
            ax.scatter(g["elapsed"], y, s=140, color=color, edgecolor=TEXT, linewidth=1.5, zorder=5)
            when = match_clock(g["minute"], g["period"])
            if g["kind"] == "og":
                match_og = og_against[(og_against["elapsed"] - g["elapsed"]).abs() < 0.5]
                who = labels.get(match_og["player"].iloc[0], match_og["player"].iloc[0]) if len(match_og) else ""
                text = f"Own goal ({who}) {when}" if who else f"Own goal {when}"
            else:
                pen = " (pen)" if g["shot_type"] == "Penalty" else ""
                text = f"{labels.get(g['player'], g['player'])}{pen} {when}"
            # Default: home labels above-left of the point, away below-right. A goal within
            # 5 minutes of the team's previous one flips to the opposite corner, so labels
            # of quick goals (Mbappé 80' and 81' in the final) can't collide. A point near
            # the bottom always gets its label above, so it can't run into the x-axis.
            above = team == home
            if prev is not None and g["elapsed"] - prev < 5:
                above = not above
            if y < 0.15 * top:
                above = True
            prev = g["elapsed"]
            ax.annotate(text, (g["elapsed"], y), xytext=(-8 if above else 8, 10 if above else -10),
                        textcoords="offset points", ha="right" if above else "left",
                        va="bottom" if above else "top", fontsize=10.5, color=TEXT, fontweight="bold")

    # Red cards: a red line at the moment of the card, labelled with the player.
    for _, rc in red_cards(ev).iterrows():  # ev already has 'elapsed' from the full match
        ax.axvline(rc["elapsed"], color=CARD_RED, lw=1.5, alpha=0.8)
        right = rc["elapsed"] > end * 0.6  # label on the side with more room
        ax.annotate(f"Red card: {labels.get(rc['player'], rc['player'])} ({rc['team']}) "
                    f"{match_clock(rc['minute'], rc['period'])}", (rc["elapsed"], top * 1.05),
                    xytext=(-6 if right else 6, 0), textcoords="offset points", color=CARD_RED,
                    fontsize=9.5, ha="right" if right else "left", va="bottom")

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
    ticklabels.append(f"{PERIOD_END[max(offsets)]}'+")
    ax.set_xticks(ticks, ticklabels)

    ax.set_xlim(0, end + 1)
    ax.set_ylim(0, top * 1.3)
    extra = "incl. extra time; " if 3 in offsets else ""
    ax.set_xlabel(f"Match time ({extra}stoppage time included, shootout excluded)", color=MUTED)
    ax.set_ylabel("Cumulative xG")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color=MUTED, alpha=0.15)
    ax.legend(loc="upper left", frameon=False, labelcolor=TEXT, fontsize=12)
    ax.set_title(title_line(match, "xG flow"), fontsize=17, fontweight="bold", pad=28, loc="left")
    return fig


def match_from_argv() -> int:
    """Match id from the command line, or the final if none is given."""
    ids = [int(a) for a in sys.argv[1:] if a.isdigit()]
    return ids[0] if ids else final_match_id()


def main() -> None:
    match_id = match_from_argv()
    match, events, labels = load(match_id)
    colors = match_colors(match["home_team"], match["away_team"])
    save(shot_map(match, events, labels, colors), "shot_map.png", match_id)
    save(xg_flow(match, events, labels, colors), "xg_flow.png", match_id)


if __name__ == "__main__":
    main()
