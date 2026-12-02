"""Where each team won / contested the ball -> report/output/pressing.png

    python report/pressing.py            # the final
    python report/pressing.py 3869486    # any match id

"Defensive action" = exactly the PPDA definition in team_stats.py: tackles,
interceptions, challenges (dribbled past) and fouls (no pressures). Penalty
shootout excluded.

StatsBomb already stores every team's events as if attacking left-to-right,
so both heatmaps are directly comparable without flipping anything:
x < 60 = own half, x > 60 = opponent's half.
"""
from __future__ import annotations

import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, to_hex
from mplsoccer import Pitch

from charts import MUTED, TEXT, match_from_argv, save, title_line
from colors import BG, match_colors, text_color_on
from load_match import SHOOTOUT_PERIOD, load
from team_stats import PPDA_OWN_MIN_X, defensive_actions

BINS = (6, 4)  # 6 zones along the pitch x 4 across = 20 x 20 yard cells


def actions_by_team(match: dict, events: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Each team's defensive actions (periods 1-4) with x/y columns."""
    ev = events[events["period"] != SHOOTOUT_PERIOD]
    actions = ev[defensive_actions(ev)].copy()
    actions["x"] = actions["location"].map(lambda loc: loc[0])
    actions["y"] = actions["location"].map(lambda loc: loc[1])
    return {t: actions[actions["team"] == t] for t in (match["home_team"], match["away_team"])}


def shares(match: dict, events: pd.DataFrame) -> dict[str, dict]:
    """Per team: number of defensive actions, % in the opponent's half, % in the PPDA zone."""
    out = {}
    for team, a in actions_by_team(match, events).items():
        n = len(a)
        out[team] = {
            "actions": n,
            "opp_half_pct": float((a["x"] > 60).mean() * 100) if n else 0.0,
            "ppda_zone_pct": float((a["x"] > PPDA_OWN_MIN_X).mean() * 100) if n else 0.0,
        }
    return out


def pressing(match: dict, events: pd.DataFrame, colors: dict):
    by_team = actions_by_team(match, events)
    share = shares(match, events)
    pitch = Pitch(pitch_type="statsbomb", pitch_color=BG, line_color=MUTED, linewidth=1, line_zorder=2)
    fig, axes = pitch.draw(nrows=1, ncols=2, figsize=(20, 8))

    # Count actions per cell, as a % of that team's total, so a team with more
    # actions doesn't automatically look "hotter". One shared colour scale (vmax).
    stats = {}
    for team, a in by_team.items():
        st = pitch.bin_statistic(a["x"], a["y"], statistic="count", bins=BINS)
        st["statistic"] = st["statistic"] / max(len(a), 1) * 100
        stats[team] = st
    vmax = max(max(s["statistic"].max() for s in stats.values()), 1)

    for ax, (team, a) in zip(axes, by_team.items()):
        cmap = LinearSegmentedColormap.from_list(team, [BG, colors[team]])  # background -> team colour
        pitch.heatmap(stats[team], ax=ax, cmap=cmap, vmin=0, vmax=vmax, edgecolors=BG, zorder=1)
        # Label each cell; the text is dark on bright cells (e.g. white-shirted teams) and white otherwise.
        st = stats[team]
        for cx, cy, v in zip(st["cx"].ravel(), st["cy"].ravel(), st["statistic"].ravel()):
            if v > 0:
                ax.text(cx, cy, f"{v:.0f}%", ha="center", va="center", fontsize=12, zorder=3,
                        color=text_color_on(to_hex(cmap(v / vmax))))
        pitch.scatter(a["x"], a["y"], ax=ax, s=12, color=TEXT, edgecolors=BG, linewidths=0.4,
                      alpha=0.45, zorder=3)

        # The halfway line (x = 60) already marks "opponent's half" on the pitch.
        ax.set_title(f"{team}: {share[team]['actions']} defensive actions · "
                     f"{share[team]['opp_half_pct']:.0f}% in the opponent's half", color=TEXT, fontsize=13, pad=10)
        ax.text(60, 82.5, "attacking direction →", ha="center", va="top", color=MUTED, fontsize=10)

    extra = "Extra time included, shootout excluded." if (events["period"] == 3).any() else "Shootout excluded."
    fig.suptitle(title_line(match, "Where each team defended"), fontsize=18, fontweight="bold",
                 color=TEXT, y=1.04)
    fig.text(0.5, 0.02, "Defensive actions = tackles, interceptions, challenges (dribbled past) and fouls, "
             f"as in PPDA; pressures excluded. Cells = % of the team's actions; dots = individual actions. {extra}",
             ha="center", color=MUTED, fontsize=10.5)
    return fig


def main() -> None:
    match_id = match_from_argv()
    match, events, _ = load(match_id)
    colors = match_colors(match["home_team"], match["away_team"])
    print("Share of defensive actions in the opponent's half (x > 60):")
    for team, s in shares(match, events).items():
        print(f"  {team}: {s['opp_half_pct']:.1f}% of {s['actions']} actions "
              f"(PPDA zone x > 48: {s['ppda_zone_pct']:.1f}%)")
    print()
    save(pressing(match, events, colors), "pressing.png", match_id)


if __name__ == "__main__":
    main()
