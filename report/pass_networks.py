"""One pass network per team, side by side -> report/output/pass_networks.png

    python report/pass_networks.py            # the final
    python report/pass_networks.py 3869486    # any match id

A pass network shows a team's shape and who combines with whom:
  node      = a player, placed at the average location of the passes he made
  node size = how many completed passes he made
  edge      = passes between two players (both directions added together),
              drawn only for pairs with 3+ passes so the picture isn't a hairball

Only completed passes from one unchanged eleven are used: average positions from
two different line-ups would be meaningless. Every substitution or red card starts
a new spell, and the network shows the team's LONGEST spell. (Using only the time
before the first change can leave a tiny sample: France v Australia had an injury
substitution after 12 minutes.) Spells under SMALL_SAMPLE_MIN minutes get a note.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd
from matplotlib.transforms import Bbox
from mplsoccer import Pitch

from charts import (BG, MUTED, TEXT, add_elapsed, match_clock, match_from_argv, red_cards, save,
                    title_line)
from colors import match_colors
from load_match import load

MIN_PAIR_PASSES = 3
SMALL_SAMPLE_MIN = 30  # spells shorter than this get a "small sample" note on the chart
WARN = "#F2B84B"       # amber for the note


@dataclass
class Network:
    nodes: pd.DataFrame   # index = player; x, y, passes
    edges: pd.DataFrame   # a, b, passes (sorted, busiest first)
    start: str            # window start as shown, e.g. "13'" or "kick-off"
    end: str              # window end, e.g. "77'" or "full time"
    minutes: float        # minutes of play in the window

    @property
    def n_passes(self) -> int:
        return int(self.nodes["passes"].sum())

    @property
    def per_minute(self) -> float:
        return self.n_passes / self.minutes if self.minutes else 0.0

    @property
    def small_sample(self) -> bool:
        return self.minutes < SMALL_SAMPLE_MIN


def lineup_changes(ev: pd.DataFrame, team: str) -> pd.DataFrame:
    """The team's substitutions and red cards, in match order."""
    subs = ev[(ev["type"] == "Substitution") & (ev["team"] == team)]
    reds = red_cards(ev)
    return pd.concat([subs, reds[reds["team"] == team]]).sort_values("index")


def longest_spell(ev: pd.DataFrame, team: str, end_minutes: float) -> tuple[int, int, str, str, float]:
    """The team's longest spell with an unchanged eleven.

    Returns (first index, last index (exclusive), start label, end label, minutes of play).
    Spells run kick-off -> change 1 -> change 2 -> ... -> full time; two changes at the
    same moment (a double substitution) just make a zero-length spell.
    """
    changes = lineup_changes(ev, team)
    bounds = ([(-1, 0.0, "kick-off")]
              + [(int(c["index"]), float(c["elapsed"]), match_clock(c["minute"], c["period"]))
                 for _, c in changes.iterrows()]
              + [(int(ev["index"].max()) + 1, end_minutes, "full time")])
    spells = [(a[0], b[0], a[2], b[2], b[1] - a[1]) for a, b in zip(bounds, bounds[1:])]
    return max(spells, key=lambda s: s[4])


def network(ev: pd.DataFrame, team: str, end_minutes: float) -> Network:
    """ev must have 'elapsed' (from add_elapsed). end_minutes = length of the match in minutes of play."""
    first, last, start, end, minutes = longest_spell(ev, team, end_minutes)
    # StatsBomb's 'index' is the order events happened in, so "in the spell" = between the two changes.
    passes = ev[
        (ev["type"] == "Pass")
        & (ev["team"] == team)
        & (ev["pass_outcome"].isna())       # completed passes have no outcome
        & (ev["index"] > first) & (ev["index"] < last)
    ].copy()
    passes["x"] = passes["location"].map(lambda loc: loc[0])
    passes["y"] = passes["location"].map(lambda loc: loc[1])

    nodes = passes.groupby("player").agg(x=("x", "mean"), y=("y", "mean"), passes=("x", "size"))

    # Count each pair once regardless of direction: sort the two names, so
    # Messi->Di María and Di María->Messi end up in the same group.
    pair = passes.apply(lambda r: tuple(sorted((r["player"], r["pass_recipient"]))), axis=1)
    edges = pair.value_counts().rename_axis("pair").reset_index(name="passes")
    if len(edges):
        edges[["a", "b"]] = pd.DataFrame(edges["pair"].tolist(), index=edges.index)
        # Only keep pairs where both players have a node (both made a pass in the window).
        edges = edges[edges["a"].isin(nodes.index) & edges["b"].isin(nodes.index)]
    else:
        edges = pd.DataFrame(columns=["a", "b", "passes"])
    return Network(nodes, edges.drop(columns="pair", errors="ignore"), start, end, minutes)


def completed_passes(ev: pd.DataFrame, team: str, before_index: int) -> int:
    return int(((ev["type"] == "Pass") & (ev["team"] == team) & ev["pass_outcome"].isna()
                & (ev["index"] < before_index)).sum())


def networks(match: dict, events: pd.DataFrame) -> tuple[dict[str, Network], dict]:
    """Both teams' networks + a like-for-like passing comparison over the same window.

    The comparison runs from kick-off to the first line-up change by either team,
    so both teams are measured over exactly the same minutes with their starting elevens.
    """
    ev, offsets = add_elapsed(events)
    teams = (match["home_team"], match["away_team"])
    nets = {t: network(ev, t, offsets["end"]) for t in teams}

    changes = pd.concat([lineup_changes(ev, t) for t in teams])
    first = changes.sort_values("index").iloc[0] if len(changes) else None
    window = float(first["elapsed"]) if first is not None else offsets["end"]
    before = first["index"] if first is not None else ev["index"].max() + 1
    same = {t: completed_passes(ev, t, before) for t in teams}
    compare = {
        "until": match_clock(first["minute"], first["period"]) if first is not None else "full time",
        "minutes": window,
        "passes": same,
        "per_minute": {t: same[t] / window if window else 0.0 for t in teams},
    }
    return nets, compare


def draw(ax, pitch: Pitch, net: Network, color: str, labels: dict, max_edge: int) -> None:
    """max_edge = busiest pair across BOTH teams, so line widths are comparable between panels."""
    shown = net.edges[net.edges["passes"] >= MIN_PAIR_PASSES]
    for _, e in shown.iterrows():
        a, b = net.nodes.loc[e["a"]], net.nodes.loc[e["b"]]
        # Width and opacity both grow with the number of passes.
        pitch.lines(a.x, a.y, b.x, b.y, ax=ax, lw=1 + 9 * e["passes"] / max_edge,
                    color=color, alpha=0.25 + 0.6 * e["passes"] / max_edge, zorder=2)
    # Node area proportional to passes made.
    sizes = 60 + 22 * net.nodes.passes
    pitch.scatter(net.nodes.x, net.nodes.y, s=sizes, ax=ax, color=BG,
                  edgecolors=color, linewidths=2.5, zorder=3)
    place_node_labels(ax, net.nodes.assign(size=sizes), labels)


def place_node_labels(ax, nodes: pd.DataFrame, labels: dict) -> None:
    """Name each node without labels overlapping each other or other nodes.

    Busiest passers are labelled first. Each label tries above, below, right, left,
    then the diagonals, and takes the first spot that is free; sizes are measured
    with the real renderer.
    """
    ax.apply_aspect()  # fixed pitch aspect: apply it so measured positions match the image
    renderer = ax.figure.canvas.get_renderer()
    px_per_pt = ax.figure.dpi / 72
    taken = []
    for _, n in nodes.iterrows():  # every node is an obstacle
        cx, cy = ax.transData.transform((n.x, n.y))
        r = math.sqrt(n["size"]) / 2 * px_per_pt
        taken.append(Bbox.from_extents(cx - r, cy - r, cx + r, cy + r))

    for player, n in nodes.sort_values("passes", ascending=False).iterrows():
        spots = []
        for ring in (1.0, 1.9):  # next to the node first, then a little further out
            r = (math.sqrt(n["size"]) / 2 + 3) * ring  # node radius + gap, in points
            spots += [((0, r + 4), "center"), ((0, -r - 4), "center"), ((r, 0), "left"), ((-r, 0), "right"),
                      ((r, r), "left"), ((-r, r), "right"), ((r, -r), "left"), ((-r, -r), "right")]
        best = None  # (number of overlaps, offset, ha, box): the first spot with 0 overlaps wins
        for offset, ha in spots:
            probe = ax.annotate(labels.get(player, player), (n.x, n.y), xytext=offset,
                                textcoords="offset points", ha=ha, va="center", fontsize=9,
                                fontweight="bold")
            box = probe.get_window_extent(renderer).padded(2)
            probe.remove()
            hits = sum(box.overlaps(t) for t in taken)
            if best is None or hits < best[0]:
                best = (hits, offset, ha, box)
            if hits == 0:
                break
        _, offset, ha, box = best
        ax.annotate(labels.get(player, player), (n.x, n.y), xytext=offset, textcoords="offset points",
                    ha=ha, va="center", fontsize=9, color=TEXT, fontweight="bold", zorder=4)
        taken.append(box)


def pass_networks(match: dict, events: pd.DataFrame, labels: dict, colors: dict):
    nets, _ = networks(match, events)
    max_edge = max([int(n.edges["passes"].max()) for n in nets.values() if len(n.edges)] + [1])

    pitch = Pitch(pitch_type="statsbomb", pitch_color=BG, line_color=MUTED, linewidth=1)
    fig, axes = pitch.draw(nrows=1, ncols=2, figsize=(20, 8))
    for ax, (team, net) in zip(axes, nets.items()):
        draw(ax, pitch, net, colors[team], labels, max_edge)
        # The two windows usually have different lengths, so show passes per minute of play too.
        ax.set_title(f"{team}: longest spell with an unchanged eleven, {net.start} to {net.end}\n"
                     f"{net.n_passes} completed passes in {net.minutes:.0f} min of play = "
                     f"{net.per_minute:.1f} per min · edges = pairs with {MIN_PAIR_PASSES}+ passes",
                     color=TEXT, fontsize=12.5, pad=10)
        ax.text(60, 82.5, "attacking direction →", ha="center", va="top", color=MUTED, fontsize=10)
        if net.small_sample:
            ax.text(2, 2, f"Small sample: this team's longest spell with an unchanged eleven was only "
                          f"{net.minutes:.0f} minutes", ha="left", va="top", color=WARN, fontsize=10.5,
                    fontweight="bold", zorder=5,
                    bbox=dict(boxstyle="round,pad=0.4", fc=BG, ec=WARN, lw=1))

    fig.suptitle(title_line(match, "Pass networks"), fontsize=18, fontweight="bold", color=TEXT,
                 y=1.06)  # above the two panel titles
    fig.text(0.5, -0.01, "Node = average location of a player's passes, size = passes made. "
             "Edge width = passes between the pair (both directions), same scale for both teams.",
             ha="center", color=MUTED, fontsize=10.5)
    return fig


def main() -> None:
    match_id = match_from_argv()
    match, events, labels = load(match_id)
    colors = match_colors(match["home_team"], match["away_team"])
    nets, compare = networks(match, events)

    for team, net in nets.items():
        print(f"\n{team}: top 3 passing pairs (longest unchanged eleven, {net.start} to {net.end}):")
        for _, e in net.edges.head(3).iterrows():
            print(f"  {labels.get(e['a'], e['a'])} ↔ {labels.get(e['b'], e['b'])}: {e['passes']} passes")

    print("\nPassing rate in each team's longest unchanged spell (completed passes per minute of play):")
    for team, net in nets.items():
        print(f"  {team}: {net.n_passes} in {net.minutes:.1f} min = {net.per_minute:.2f} per min")
    print(f"Same window for both, kick-off to {compare['until']} ({compare['minutes']:.1f} min of play):")
    for team, n in compare["passes"].items():
        print(f"  {team}: {n} completed passes = {compare['per_minute'][team]:.2f} per min")
    print()
    save(pass_networks(match, events, labels, colors), "pass_networks.png", match_id)


if __name__ == "__main__":
    main()
