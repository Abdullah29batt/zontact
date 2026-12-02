"""Step 4: one pass network per team, side by side -> report/output/pass_networks.png

    python report/pass_networks.py

A pass network shows a team's shape and who combines with whom:
  node      = a player, placed at the average location of the passes he made
  node size = how many completed passes he made
  edge      = passes between two players (both directions added together),
              drawn only for pairs with 3+ passes so the picture isn't a hairball

Only completed passes before each team's FIRST substitution are used. After a
substitution the 11 players change, so the average positions would mix two
different line-ups.
"""
from __future__ import annotations

import pandas as pd
from mplsoccer import Pitch

from charts import ARGENTINA, BG, FRANCE, MUTED, TEXT, add_elapsed, match_clock, save
from load_match import SHOOTOUT_PERIOD, load

MIN_PAIR_PASSES = 3


def first_substitution(events: pd.DataFrame, team: str) -> pd.Series:
    """The team's first Substitution event (the row, so we have its index and minute)."""
    subs = events[(events["type"] == "Substitution") & (events["team"] == team)]
    return subs.sort_values("index").iloc[0]


def network(events: pd.DataFrame, team: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Return (nodes, edges, first substitution) for one team."""
    sub = first_substitution(events, team)
    # StatsBomb's 'index' is the order events happened in, so "before the sub" = smaller index.
    passes = events[
        (events["type"] == "Pass")
        & (events["team"] == team)
        & (events["pass_outcome"].isna())       # completed passes have no outcome
        & (events["index"] < sub["index"])
    ].copy()
    passes["x"] = passes["location"].map(lambda loc: loc[0])
    passes["y"] = passes["location"].map(lambda loc: loc[1])

    nodes = passes.groupby("player").agg(x=("x", "mean"), y=("y", "mean"), passes=("x", "size"))

    # Count each pair once regardless of direction: sort the two names, so
    # Messi->Di María and Di María->Messi end up in the same group.
    pair = passes.apply(lambda r: tuple(sorted((r["player"], r["pass_recipient"]))), axis=1)
    edges = pair.value_counts().rename_axis("pair").reset_index(name="passes")
    edges[["a", "b"]] = pd.DataFrame(edges["pair"].tolist(), index=edges.index)
    # Only keep pairs where both players have a node (both made a pass before the sub).
    edges = edges[edges["a"].isin(nodes.index) & edges["b"].isin(nodes.index)]
    return nodes, edges.drop(columns="pair"), sub


def draw(ax, pitch: Pitch, nodes, edges, color: str, labels: dict, max_edge: int) -> None:
    """max_edge = busiest pair across BOTH teams, so line widths are comparable between panels."""
    shown = edges[edges["passes"] >= MIN_PAIR_PASSES]
    for _, e in shown.iterrows():
        a, b = nodes.loc[e["a"]], nodes.loc[e["b"]]
        # Width and opacity both grow with the number of passes.
        pitch.lines(a.x, a.y, b.x, b.y, ax=ax, lw=1 + 9 * e["passes"] / max_edge,
                    color=color, alpha=0.25 + 0.6 * e["passes"] / max_edge, zorder=2)
    # Node area proportional to passes made.
    pitch.scatter(nodes.x, nodes.y, s=60 + 22 * nodes.passes, ax=ax, color=BG,
                  edgecolors=color, linewidths=2.5, zorder=3)
    for player, n in nodes.iterrows():
        pitch.annotate(labels.get(player, player), (n.x, n.y - 4.2), ax=ax, ha="center", va="center",
                       fontsize=9, color=TEXT, fontweight="bold", zorder=4)


def completed_passes(events: pd.DataFrame, team: str, before_index: int) -> int:
    return int(((events["type"] == "Pass") & (events["team"] == team) & events["pass_outcome"].isna()
                & (events["index"] < before_index)).sum())


def main() -> None:
    match, events, labels = load()
    teams = {match["home_team"]: ARGENTINA, match["away_team"]: FRANCE}
    # 'elapsed' = minutes of actual play since kick-off (stoppage time included), so the
    # windows can be compared fairly: Argentina's 64' sub comes after ~71 minutes of play.
    events, _ = add_elapsed(events[events["period"] != SHOOTOUT_PERIOD])

    pitch = Pitch(pitch_type="statsbomb", pitch_color=BG, line_color=MUTED, linewidth=1)
    fig, axes = pitch.draw(nrows=1, ncols=2, figsize=(20, 8))

    networks = {team: network(events, team) for team in teams}
    max_edge = max(edges["passes"].max() for _, edges, _ in networks.values())

    for ax, (team, color) in zip(axes, teams.items()):
        nodes, edges, sub = networks[team]
        draw(ax, pitch, nodes, edges, color, labels, max_edge)
        minute = match_clock(sub["minute"], sub["period"])
        off = labels.get(sub["player"], sub["player"])
        # The two windows have different lengths, so show passes per minute of play too.
        n, per_min = int(nodes.passes.sum()), nodes.passes.sum() / sub["elapsed"]
        ax.set_title(f"{team}: completed passes until the first substitution ({minute}, {off} off)\n"
                     f"{n} passes in {sub['elapsed']:.0f} min of play = {per_min:.1f} per min · "
                     f"edges = pairs with {MIN_PAIR_PASSES}+ passes", color=TEXT, fontsize=12.5, pad=10)
        ax.text(60, 82.5, "attacking direction →", ha="center", va="top", color=MUTED, fontsize=10)

        top = edges.head(3)
        print(f"\n{team}: top 3 passing pairs (until {minute}):")
        for _, e in top.iterrows():
            print(f"  {labels.get(e['a'], e['a'])} ↔ {labels.get(e['b'], e['b'])}: {e['passes']} passes")

    # Like-for-like comparison: both teams over the same window, from kick-off to the
    # earlier of the two first substitutions.
    first = min((s for _, _, s in networks.values()), key=lambda s: s["index"])
    print(f"\nPassing rate over each team's own window (completed passes per minute of play):")
    for team, (nodes, _, sub) in networks.items():
        print(f"  {team}: {int(nodes.passes.sum())} in {sub['elapsed']:.1f} min = "
              f"{nodes.passes.sum() / sub['elapsed']:.2f} per min")
    print(f"Same window for both, kick-off to {match_clock(first['minute'], first['period'])} "
          f"({first['elapsed']:.1f} min of play):")
    for team in teams:
        n = completed_passes(events, team, first["index"])
        print(f"  {team}: {n} completed passes = {n / first['elapsed']:.2f} per min")

    fig.suptitle(f"{match['home_team']} {match['home_score']}–{match['away_score']} {match['away_team']}  ·  "
                 "World Cup final 2022  ·  Pass networks", fontsize=18, fontweight="bold", color=TEXT,
                 y=1.06)  # above the two panel titles
    fig.text(0.5, -0.01, "Node = average location of a player's passes, size = passes made. "
             "Edge width = passes between the pair (both directions), same scale for both teams.",
             ha="center", color=MUTED, fontsize=10.5)
    print()
    save(fig, "pass_networks.png")


if __name__ == "__main__":
    main()
