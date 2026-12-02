""""Who deserved to win?" -- Monte Carlo on xG -> report/output/win_probability.png

    python report/win_probability.py            # the final
    python report/win_probability.py 3869486    # any match id

THE MODEL
Every shot gets a weighted coin flip: it goes in with probability = its StatsBomb
xG (a Bernoulli trial). Play all of the match's shots once and you get one
possible scoreline; repeat 100,000 times and the share of runs that the home team
won / drew / lost estimates how the chances "should" have turned out.
Periods 1-4 (incl. extra time); the penalty shootout is excluded.

THREE WAYS TO COUNT PENALTIES (see chances.py)
  non_penalty      non-penalty shots only: penalties AND the chances that earned them are gone
  all              all shots, each penalty at ~0.78 xG
  chance_adjusted  non-penalty shots + the chance that earned each penalty (the default):
                   a foul is valued as a shot from where it happened; a handball that
                   blocked a shot is that shot, which is already in the list
Own goals (all modes): not a guaranteed goal but the chance they came from: the shot
that led to it (already in the list) or an estimated shot from where it was turned in.

WHY IT IS REASONABLE
xG already measures chance quality (distance, angle, body part, defenders,
keeper position ...). Adding up independent coin flips turns "who created better
chances" into an intuitive win probability, and it is the standard way analysts
build "xG-deserved" results.

WHY IT IS SIMPLIFIED (limits)
1. Shots aren't independent. A rebound only exists because the first shot was
   saved (Messi's 108' goal in the final came from a rebound), yet the model can
   score both. Sequences of shots in one attack get double-counted.
2. Game state changes behaviour. A team that goes 2-0 up sits deeper and the
   other side throws players forward. In a simulated world with a different score,
   the teams would have played differently and taken different shots. The model
   replays the real shots no matter what the simulated score is.
3. xG is only chance quality. It ignores finishing skill, goalkeeping, and chances
   that never became a shot (a cut-back that nobody reached).
4. Penalties are almost a coin toss weighted at ~0.78, and whether a foul gives a
   penalty is a referee decision, not chance creation. That's why the result is
   shown three ways. The chance-adjusted value of a foul is a location estimate,
   raised to a 1v1 value when the StatsBomb 360 frame shows no defender between
   the fouled player and the goal (see chances.py). A 1v1 from a tight angle is
   still valued as an average 1v1.
"""
from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from chances import own_goal_chances, penalty_chances
from charts import MUTED, TEXT, match_from_argv, save, title_line
from colors import BG, match_colors
from load_match import SHOOTOUT_PERIOD, load

# mode -> (title, seed offset). Offsets 0 and 1 keep the earlier published numbers.
# Chance-adjusted shares the non-penalty seed, so a match without penalties or own
# goals (identical inputs) gives exactly the same result in both modes.
MODES = {
    "non_penalty": ("Non-penalty shots only", 0),
    "all": ("All shots incl. penalties", 1),
    "chance_adjusted": ("Chance-adjusted", 0),
}
DEFAULT_MODE = "chance_adjusted"

N_SIMS = 100_000
SEED = 42  # fixed so the numbers are identical on every run
# Heatmap axes stop at the goal count that 99% of simulated matches stay within
# (but always far enough to show the real score); rarer higher counts are folded
# into the last row/column ("N+"), so nothing is dropped.
AXIS_QUANTILE = 0.99
CMAP = LinearSegmentedColormap.from_list("prob", [BG, "#2B4A75", "#C9D6EA"])


@dataclass
class Simulation:
    name: str
    mode: str
    n_sims: int
    home_goals: np.ndarray   # simulated goals per run
    away_goals: np.ndarray
    real: tuple[int, int]    # real score counted the same way as the simulation
    xg: tuple[float, float]  # team xG in this mode (shots + chances that earned penalties)
    shots: tuple[int, int]   # chances simulated per team (shots + extra chances)
    own_goal_xg: tuple[float, float] = (0.0, 0.0)  # estimated xG of own-goal chances added per team

    @property
    def probs(self) -> dict[str, float]:
        h, a = self.home_goals, self.away_goals
        return {"home": float((h > a).mean()), "draw": float((h == a).mean()), "away": float((h < a).mean())}

    @property
    def p_real(self) -> float:
        return float(((self.home_goals == self.real[0]) & (self.away_goals == self.real[1])).mean())


def simulate_goals(xg: np.ndarray, n_sims: int, rng: np.random.Generator) -> np.ndarray:
    """Simulated goals for one team, one entry per simulated match.

    rng.random((n_sims, n_shots)) draws a uniform number for every shot in every run;
    "< xg" turns it into a goal with probability xg. Summing across a row = goals in that run.
    """
    return (rng.random((n_sims, len(xg))) < xg).sum(axis=1)


def simulate(match: dict, events: pd.DataFrame, mode: str = DEFAULT_MODE,
             n_sims: int = N_SIMS, seed: int = SEED) -> Simulation:
    name, seed_offset = MODES[mode]
    home, away = match["home_team"], match["away_team"]
    ev = events[events["period"] != SHOOTOUT_PERIOD]
    shots = ev[ev["type"] == "Shot"]
    if mode != "all":
        shots = shots[shots["shot_type"] != "Penalty"]
    pens = penalty_chances(events)
    owns = own_goal_chances(events)

    # Each scenario gets its own generator from the same seed, so results don't depend
    # on which scenario was run first (e.g. the order of clicks in the app).
    rng = np.random.default_rng([seed, seed_offset])
    goals, xg, n, real, og_xg = {}, {}, {}, {}, {}
    for team in (home, away):
        s = shots[shots["team"] == team]
        # Extra chances that are not already a shot in the list:
        denied = [c.xg for c in pens if c.team == team and not c.already_a_shot] if mode == "chance_adjusted" else []
        own = [c.xg for c in owns if c.team == team and not c.already_a_shot]
        chances = np.concatenate([s["shot_statsbomb_xg"].to_numpy(), denied, own])
        goals[team] = simulate_goals(chances, n_sims, rng)
        xg[team] = float(s["shot_statsbomb_xg"].sum()) + sum(denied)
        og_xg[team] = float(sum(own))
        n[team] = len(chances)
        # The real score counted the same way: goals from the shots in scope, plus own goals,
        # plus (chance-adjusted) the penalties scored, which stand for the chances that earned them.
        pen_goals = sum(c.scored for c in pens if c.team == team) if mode == "chance_adjusted" else 0
        real[team] = (int((s["shot_outcome"] == "Goal").sum())
                      + sum(1 for c in owns if c.team == team) + pen_goals)

    return Simulation(name, mode, n_sims, goals[home], goals[away], (real[home], real[away]),
                      (xg[home], xg[away]), (n[home], n[away]), (og_xg[home], og_xg[away]))


def grid_limits(sims: list[Simulation]) -> tuple[int, int]:
    """Shared axis ranges for one or more heatmaps (always including the real scores)."""
    h_max = max(max(int(np.quantile(s.home_goals, AXIS_QUANTILE)), s.real[0]) for s in sims)
    a_max = max(max(int(np.quantile(s.away_goals, AXIS_QUANTILE)), s.real[1]) for s in sims)
    return max(h_max, 1), max(a_max, 1)


def scoreline_grid(sim: Simulation, h_max: int, a_max: int) -> np.ndarray:
    """grid[a, h] = share of runs ending home h - away a (rows = away goals, cols = home goals)."""
    h, a = np.minimum(sim.home_goals, h_max), np.minimum(sim.away_goals, a_max)
    grid = np.zeros((a_max + 1, h_max + 1))
    np.add.at(grid, (a, h), 1)  # count every run in its (away, home) cell
    return grid / sim.n_sims


def draw_grid(ax, sim: Simulation, h_max: int, a_max: int, match: dict, colors: dict) -> None:
    home, away = match["home_team"], match["away_team"]
    grid = scoreline_grid(sim, h_max, a_max)
    ax.imshow(grid * 100, origin="lower", cmap=CMAP, vmin=0)
    for a in range(grid.shape[0]):
        for h in range(grid.shape[1]):
            p = grid[a, h] * 100
            is_real = (h, a) == (min(sim.real[0], h_max), min(sim.real[1], a_max))
            if p >= 0.5 or is_real:  # the real score's cell is always labelled, however unlikely
                text = f"{p:.0f}%" if p >= 1 else (f"{p:.1f}%" if is_real else "<1%")
                if is_real:  # say so inside the outlined cell, where it can't collide with anything
                    text += f"\nreal {sim.real[0]}–{sim.real[1]}"
                ax.text(h, a, text, ha="center", va="center", linespacing=1.4,
                        fontsize=9.5, fontweight="bold" if is_real else "normal",
                        color=BG if p > grid.max() * 100 * 0.6 else TEXT)
    # Outline the real score.
    rh, ra = min(sim.real[0], h_max), min(sim.real[1], a_max)
    ax.add_patch(Rectangle((rh - 0.5, ra - 0.5), 1, 1, fill=False, ec=TEXT, lw=2.5, zorder=3))
    for axis, n in ((ax.xaxis, grid.shape[1]), (ax.yaxis, grid.shape[0])):
        axis.set_ticks(range(n), [str(t) for t in range(n - 1)] + [f"{n - 1}+"])
    ax.set_xlabel(f"{home} goals", color=colors[home], fontsize=12)
    ax.set_ylabel(f"{away} goals", color=colors[away], fontsize=12)
    p = sim.probs
    ax.set_title(f"{sim.name}\n{home} win {p['home']:.0%}  ·  draw {p['draw']:.0%}  ·  {away} win {p['away']:.0%}",
                 color=TEXT, fontsize=12.5, pad=10)
    for spine in ax.spines.values():
        spine.set_visible(False)


def scoreline_figure(match: dict, sims: list[Simulation], colors: dict, compact: bool = False):
    """One heatmap per simulation, side by side, sharing axis ranges.

    compact=True (the app): no figure title or footer, because the page around it
    already shows the match and explains the model; the grid then gets all the space.
    """
    h_max, a_max = grid_limits(sims)
    size = (6.5, 5.5) if compact else (8.5 * len(sims), 7.5)
    fig, axes = plt.subplots(1, len(sims), figsize=size, squeeze=False)
    for ax, sim in zip(axes[0], sims):
        draw_grid(ax, sim, h_max, a_max, match, colors)
    fig.tight_layout()
    if compact:
        return fig
    fig.suptitle(title_line(match, f"Simulated scorelines ({sims[0].n_sims:,} runs)"),
                 fontsize=17 if len(sims) > 1 else 14, fontweight="bold", color=TEXT, y=1.07)
    fig.text(0.5, -0.06, "Each chance scores with probability = its xG. Periods 1–4, shootout excluded. "
             "Chance-adjusted = non-penalty shots + the chances that earned penalties; own goals are "
             "simulated as the chance they came from. Cells = share of simulated matches with that score.",
             ha="center", color=MUTED, fontsize=10.5 if len(sims) > 1 else 9)
    return fig


def main() -> None:
    match_id = match_from_argv()
    match, events, _ = load(match_id)
    home, away = match["home_team"], match["away_team"]
    sims = [simulate(match, events, mode) for mode in ("non_penalty", "chance_adjusted", "all")]
    for sim in sims:
        p = sim.probs
        og = f" (+ own-goal chances {sim.own_goal_xg[0]:.2f} / {sim.own_goal_xg[1]:.2f})" if any(sim.own_goal_xg) else ""
        print(f"\n{sim.name}: {home} {sim.shots[0]} chances / {sim.xg[0]:.2f} xG, "
              f"{away} {sim.shots[1]} chances / {sim.xg[1]:.2f} xG{og}")
        print(f"  P({home} win) = {p['home']:.1%}   P(draw) = {p['draw']:.1%}   P({away} win) = {p['away']:.1%}")
        print(f"  Real score {sim.real[0]}-{sim.real[1]}: simulated in {sim.p_real:.1%} of runs")
        print(f"  Mean simulated goals: {home} {sim.home_goals.mean():.2f}, {away} {sim.away_goals.mean():.2f}")
    print()
    save(scoreline_figure(match, sims, match_colors(home, away)), "win_probability.png", match_id)


if __name__ == "__main__":
    main()
