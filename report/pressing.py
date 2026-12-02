"""Step 5: where each team won / contested the ball -> report/output/pressing.png

    python report/pressing.py

"Defensive action" = exactly the PPDA definition in team_stats.py: tackles,
interceptions, challenges (dribbled past) and fouls (no pressures). Penalty
shootout excluded.

StatsBomb already stores every team's events as if attacking left-to-right,
so both heatmaps are directly comparable without flipping anything:
x < 60 = own half, x > 60 = opponent's half.
"""
from __future__ import annotations

import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from mplsoccer import Pitch

from charts import ARGENTINA, BG, FRANCE, MUTED, TEXT, save
from load_match import SHOOTOUT_PERIOD, load
from team_stats import PPDA_OWN_MIN_X, defensive_actions

BINS = (6, 4)  # 6 zones along the pitch x 4 across = 20 x 20 yard cells


def main() -> None:
    match, events, _ = load()
    teams = {match["home_team"]: ARGENTINA, match["away_team"]: FRANCE}
    ev = events[events["period"] != SHOOTOUT_PERIOD]
    actions = ev[defensive_actions(ev)].copy()
    actions["x"] = actions["location"].map(lambda loc: loc[0])
    actions["y"] = actions["location"].map(lambda loc: loc[1])

    pitch = Pitch(pitch_type="statsbomb", pitch_color=BG, line_color=MUTED, linewidth=1, line_zorder=2)
    fig, axes = pitch.draw(nrows=1, ncols=2, figsize=(20, 8))

    # Count actions per cell, as a % of that team's total, so a team with more
    # actions doesn't automatically look "hotter". One shared colour scale (vmax).
    stats = {}
    for team in teams:
        a = actions[actions["team"] == team]
        st = pitch.bin_statistic(a["x"], a["y"], statistic="count", bins=BINS)
        st["statistic"] = st["statistic"] / len(a) * 100
        stats[team] = st
    vmax = max(s["statistic"].max() for s in stats.values())

    print("Share of defensive actions in the opponent's half (x > 60):")
    for ax, (team, color) in zip(axes, teams.items()):
        a = actions[actions["team"] == team]
        cmap = LinearSegmentedColormap.from_list(team, [BG, color])  # background -> team colour
        pitch.heatmap(stats[team], ax=ax, cmap=cmap, vmin=0, vmax=vmax, edgecolors=BG, zorder=1)
        pitch.label_heatmap(stats[team], ax=ax, str_format="{:.0f}%", color=TEXT, fontsize=12,
                            ha="center", va="center", exclude_zeros=True, zorder=3)
        pitch.scatter(a["x"], a["y"], ax=ax, s=12, color=TEXT, alpha=0.35, zorder=3)

        # The halfway line (x = 60) already marks "opponent's half" on the pitch.
        opp_half = (a["x"] > 60).mean() * 100
        in_zone = (a["x"] > PPDA_OWN_MIN_X).mean() * 100
        print(f"  {team}: {opp_half:.1f}% of {len(a)} actions (PPDA zone x > 48: {in_zone:.1f}%)")
        ax.set_title(f"{team}: {len(a)} defensive actions · {opp_half:.0f}% in the opponent's half",
                     color=TEXT, fontsize=13, pad=10)
        ax.text(60, 82.5, "attacking direction →", ha="center", va="top", color=MUTED, fontsize=10)

    fig.suptitle(f"{match['home_team']} {match['home_score']}–{match['away_score']} {match['away_team']}  ·  "
                 "World Cup final 2022  ·  Where each team defended", fontsize=18, fontweight="bold",
                 color=TEXT, y=1.04)
    fig.text(0.5, 0.02, "Defensive actions = tackles, interceptions, challenges (dribbled past) and fouls, "
             "as in PPDA; pressures excluded. Cells = % of the team's actions; dots = individual actions. "
             "Extra time included, shootout excluded.", ha="center", color=MUTED, fontsize=10.5)

    print()
    save(fig, "pressing.png")


if __name__ == "__main__":
    main()
