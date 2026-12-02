"""Step 6: "who deserved to win?" -- Monte Carlo on xG -> report/output/win_probability.png

    python report/win_probability.py

THE MODEL
Every shot gets a weighted coin flip: it goes in with probability = its StatsBomb
xG (a Bernoulli trial). Play all of the match's shots once and you get one
possible scoreline; repeat 100,000 times and the share of runs that Argentina
won / drew / lost estimates how the chances "should" have turned out.
Periods 1-4 (incl. extra time); the penalty shootout is excluded.

WHY IT IS REASONABLE
xG already measures chance quality (distance, angle, body part, defenders,
keeper position ...). Adding up independent coin flips turns "who created better
chances" into an intuitive win probability, and it is the standard way analysts
build "xG-deserved" results.

WHY IT IS SIMPLIFIED (limits)
1. Shots aren't independent. A rebound only exists because the first shot was
   saved (Messi's 108' goal came from a rebound), yet the model can score both.
   Sequences of shots in one attack get double-counted.
2. Game state changes behaviour. After going 2-0 up, Argentina sat deeper and
   France threw players forward. In a simulated world where the score is
   different, the teams would have played differently and taken different shots.
   The model replays the real shots no matter what the simulated score is.
3. xG is only chance quality. It ignores finishing skill (Mbappé vs an average
   player), goalkeeping, and chances that never became a shot (a cut-back that
   nobody reached).
4. Penalties are almost a coin toss weighted at ~0.78, and whether a foul gives
   a penalty is a referee decision, not chance creation. That's why the result is
   shown both without and with penalties.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from charts import ARGENTINA, BG, FRANCE, MUTED, TEXT, save
from load_match import SHOOTOUT_PERIOD, load

N_SIMS = 100_000
SEED = 42  # fixed so the numbers are identical on every run
# Heatmap axes stop at the goal count that 99% of simulated matches stay within;
# the rare higher counts are folded into the last row/column ("N+"), so nothing is dropped.
AXIS_QUANTILE = 0.99


def simulate(xg_home: np.ndarray, xg_away: np.ndarray, rng: np.random.Generator):
    """Simulated goals per team, one entry per simulated match.

    rng.random((N, n_shots)) draws a uniform number for every shot in every run;
    "< xg" turns it into a goal with probability xg. Summing across a row = goals in that run.
    """
    home = (rng.random((N_SIMS, len(xg_home))) < xg_home).sum(axis=1)
    away = (rng.random((N_SIMS, len(xg_away))) < xg_away).sum(axis=1)
    return home, away


def outcome_probs(home: np.ndarray, away: np.ndarray) -> dict[str, float]:
    return {"home win": (home > away).mean(), "draw": (home == away).mean(), "away win": (home < away).mean()}


def scoreline_grid(home: np.ndarray, away: np.ndarray, h_max: int, a_max: int) -> np.ndarray:
    """grid[a, h] = share of runs ending home h - away a (rows = away goals, cols = home goals)."""
    h, a = np.minimum(home, h_max), np.minimum(away, a_max)
    grid = np.zeros((a_max + 1, h_max + 1))
    np.add.at(grid, (a, h), 1)  # count every run in its (away, home) cell
    return grid / len(home)


def draw_grid(ax, grid, real: tuple[int, int], title: str, home: str, away: str, cmap) -> None:
    ax.imshow(grid * 100, origin="lower", cmap=cmap, vmin=0)
    for a in range(grid.shape[0]):
        for h in range(grid.shape[1]):
            p = grid[a, h] * 100
            if p >= 0.5:
                ax.text(h, a, f"{p:.0f}%" if p >= 1 else "<1%", ha="center", va="center",
                        fontsize=9.5, color=BG if p > grid.max() * 100 * 0.6 else TEXT)
    # Outline the real score.
    rh, ra = real
    ax.add_patch(Rectangle((rh - 0.5, ra - 0.5), 1, 1, fill=False, ec=TEXT, lw=2.5, zorder=3))
    ax.annotate(f"real: {rh}–{ra}", (rh + 0.5, ra + 0.5), xytext=(6, 6), textcoords="offset points",
                color=TEXT, fontsize=11, fontweight="bold")
    for axis, n in ((ax.xaxis, grid.shape[1]), (ax.yaxis, grid.shape[0])):
        axis.set_ticks(range(n), [str(t) for t in range(n - 1)] + [f"{n - 1}+"])
    ax.set_xlabel(f"{home} goals", color=ARGENTINA, fontsize=12)
    ax.set_ylabel(f"{away} goals", color=FRANCE, fontsize=12)
    ax.set_title(title, color=TEXT, fontsize=12.5, pad=10)
    for spine in ax.spines.values():
        spine.set_visible(False)


def main() -> None:
    match, events, _ = load()
    home, away = match["home_team"], match["away_team"]
    shots = events[(events["type"] == "Shot") & (events["period"] != SHOOTOUT_PERIOD)]
    is_pen = shots["shot_type"] == "Penalty"
    is_goal = shots["shot_outcome"] == "Goal"

    def xg(team, mask):
        return shots.loc[(shots["team"] == team) & mask, "shot_statsbomb_xg"].to_numpy()

    def goals(team, mask):
        return int(((shots["team"] == team) & mask & is_goal).sum())

    everything = pd.Series(True, index=shots.index)
    scenarios = {
        "Non-penalty shots only": ~is_pen,
        "All shots incl. penalties": everything,
    }

    # 1) Simulate both scenarios first ...
    rng = np.random.default_rng(SEED)
    sims = {}
    for name, mask in scenarios.items():
        h_xg, a_xg = xg(home, mask), xg(away, mask)
        sims[name] = (mask, h_xg, a_xg, *simulate(h_xg, a_xg, rng))

    # 2) ... so both heatmaps can share the same axis ranges.
    h_max = int(max(np.quantile(s[3], AXIS_QUANTILE) for s in sims.values()))
    a_max = int(max(np.quantile(s[4], AXIS_QUANTILE) for s in sims.values()))

    cmap = LinearSegmentedColormap.from_list("prob", [BG, "#2B4A75", "#C9D6EA"])
    fig, axes = plt.subplots(1, 2, figsize=(17, 7.5))

    for ax, (name, (mask, h_xg, a_xg, h_sim, a_sim)) in zip(axes, sims.items()):
        probs = outcome_probs(h_sim, a_sim)
        real = (goals(home, mask), goals(away, mask))
        p_real = ((h_sim == real[0]) & (a_sim == real[1])).mean()

        print(f"\n{name}: {home} {len(h_xg)} shots / {h_xg.sum():.2f} xG, "
              f"{away} {len(a_xg)} shots / {a_xg.sum():.2f} xG")
        print(f"  P({home} win) = {probs['home win']:.1%}   P(draw) = {probs['draw']:.1%}   "
              f"P({away} win) = {probs['away win']:.1%}")
        print(f"  Real score {real[0]}-{real[1]}: simulated in {p_real:.1%} of runs")
        print(f"  Mean simulated goals: {home} {h_sim.mean():.2f}, {away} {a_sim.mean():.2f}")

        title = (f"{name}\n{home} win {probs['home win']:.0%}  ·  draw {probs['draw']:.0%}  ·  "
                 f"{away} win {probs['away win']:.0%}")
        draw_grid(ax, scoreline_grid(h_sim, a_sim, h_max, a_max), real, title, home, away, cmap)

    fig.tight_layout()
    fig.suptitle(f"{home} {match['home_score']}–{match['away_score']} {away}  ·  World Cup final 2022  ·  "
                 f"Simulated scorelines ({N_SIMS:,} runs)", fontsize=17, fontweight="bold", color=TEXT, y=1.07)
    fig.text(0.5, -0.06, "Each shot scores with probability = its StatsBomb xG. Periods 1–4, shootout excluded. "
             "Cells = share of simulated matches with that score.", ha="center", color=MUTED, fontsize=10.5)

    print()
    save(fig, "win_probability.png")


if __name__ == "__main__":
    main()
