"""Pitch visualisations: shot map, pass network and xG map (mplsoccer)."""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from mplsoccer import Pitch

BACKGROUND = "#1a1a2e"


def _pitch(figsize):
    pitch = Pitch(pitch_color="grass", line_color="white", stripe=True)
    fig, ax = pitch.draw(figsize=figsize)
    fig.patch.set_facecolor(BACKGROUND)
    return pitch, fig, ax


def shot_map(events: pd.DataFrame, flip_team: str, colors: dict[str, str], title: str):
    """Shots of both teams; ``flip_team`` is mirrored so it attacks right-to-left.

    Goals are stars, other shots circles, both in the team's colour.
    """
    pitch, fig, ax = _pitch((12, 8))
    shots = events[events["type"] == "Shot"]
    for _, shot in shots.iterrows():
        x, y = shot["location"][0], shot["location"][1]
        if shot["team"] == flip_team:
            x, y = 120 - x, 80 - y
        is_goal = shot["shot_outcome"] == "Goal"
        pitch.scatter(x, y, ax=ax, c=colors[shot["team"]], s=500 if is_goal else 150,
                      marker="*" if is_goal else "o", edgecolors="black", linewidths=1, zorder=3)

    for team, color in colors.items():
        arrow = "←" if team == flip_team else "→"
        ax.scatter([], [], c=color, s=150, edgecolors="black", label=f"{team} {arrow}")
    ax.scatter([], [], c="lightgrey", s=500, marker="*", edgecolors="black", label="Goal")
    ax.legend(loc="upper left", facecolor=BACKGROUND, labelcolor="white", fontsize=11)
    ax.set_title(title, fontsize=16, color="white", pad=20)
    return fig


def pass_network(events: pd.DataFrame, team: str, title: str, period: int = 1, color: str = "red",
                 labels: dict[str, str] | None = None):
    """Completed passes of one team in one period.

    Node = player's average pass location (size = passes made);
    edge width = number of passes between the two players.
    ``labels`` maps player_name -> label (default: last word of the name).
    """
    labels = labels or {}
    passes = events[
        (events["type"] == "Pass")
        & (events["team"] == team)
        & (events["period"] == period)
        & (events["pass_outcome"].isna())  # completed passes have no outcome
    ].copy()
    passes["x"] = passes["location"].str[0]
    passes["y"] = passes["location"].str[1]

    nodes = passes.groupby("player").agg(x=("x", "mean"), y=("y", "mean"), count=("x", "count"))
    edges = passes.groupby(["player", "pass_recipient"]).size().reset_index(name="passes")

    pitch, fig, ax = _pitch((14, 9))
    for _, e in edges.iterrows():
        if e["player"] not in nodes.index or e["pass_recipient"] not in nodes.index:
            continue  # recipient never made a completed pass this period
        a, b = nodes.loc[e["player"]], nodes.loc[e["pass_recipient"]]
        ax.plot([a.x, b.x], [a.y, b.y], color="white", alpha=0.5, linewidth=e["passes"] * 0.4, zorder=2)

    for player, n in nodes.iterrows():
        pitch.scatter(n.x, n.y, ax=ax, s=n["count"] * 20 + 200, c=color,
                      edgecolors="white", linewidths=2, zorder=4)
        ax.annotate(labels.get(player, player.split()[-1]), (n.x, n.y), fontsize=8, color="white", fontweight="bold",
                    ha="center", va="bottom", xytext=(0, 12), textcoords="offset points")

    ax.set_title(title, fontsize=16, color="white", pad=20)
    return fig


def xg_map(features: pd.DataFrame, xg: pd.Series, title: str):
    """Every shot coloured by its predicted xG."""
    pitch, fig, ax = _pitch((14, 9))
    sc = pitch.scatter(features["x"], features["y"], c=xg, cmap="RdYlGn", s=100,
                       edgecolors="black", linewidths=0.5, ax=ax, zorder=3)
    cbar = plt.colorbar(sc, ax=ax, shrink=0.6)
    cbar.set_label("xG value", color="white")
    cbar.ax.yaxis.set_tick_params(color="white", labelcolor="white")
    ax.set_title(title, fontsize=16, color="white", pad=20)
    return fig
