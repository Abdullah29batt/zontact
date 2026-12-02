"""Team stats for any match -> report/output/team_stats.csv

    python report/team_stats.py            # the final
    python report/team_stats.py 3869486    # any match id (-> report/output/<id>/)

Everything excludes the penalty shootout (period 5): it is not part of the
match itself (in the final it would add 8 "shots" at 0.78 xG each).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from chances import chance_adjusted_xg
from load_match import SHOOTOUT_PERIOD, goals_by_team, load

OUTPUT_DIR = Path(__file__).resolve().parent / "output"

# StatsBomb shot outcomes that count as "on target": the keeper had to save it, or it went in.
ON_TARGET = {"Goal", "Saved", "Saved To Post"}

# PPDA zone. StatsBomb records every event as if the team is attacking left-to-right
# on a 120 x 80 pitch (x = 0 own goal line, x = 120 opponent's goal line).
# "The opponent's own defensive 60%" = x < 72 in the opponent's coordinates,
# which is the same area as x > 48 in the pressing team's coordinates.
PPDA_OPP_MAX_X = 0.6 * 120   # 72
PPDA_OWN_MIN_X = 120 - PPDA_OPP_MAX_X  # 48


def _x(series: pd.Series) -> pd.Series:
    """x coordinate from a 'location' column ([x, y] per event)."""
    return series.map(lambda loc: loc[0])


def defensive_actions(ev: pd.DataFrame) -> pd.Series:
    """True for events that count as a defensive action in PPDA.

    Standard PPDA definition (Colin Trainor, 2014): tackles + interceptions +
    challenges + fouls. In StatsBomb events that is:
      - Duel with duel_type == "Tackle"  -> tackles (won or lost)
      - Interception                      -> interceptions
      - Dribbled Past                     -> challenges: the defender tried to win the
                                             ball and was beaten
      - Foul Committed                    -> fouls, except offensive fouls and dives,
                                             which are committed by the attacking side
    Pressures are NOT included (standard PPDA predates pressure data), and neither
    are aerial duels, blocks, clearances or ball recoveries.
    """
    tackle = (ev["type"] == "Duel") & (ev["duel_type"] == "Tackle")
    interception = ev["type"] == "Interception"
    challenge = ev["type"] == "Dribbled Past"
    foul = (
        (ev["type"] == "Foul Committed")
        & (ev["foul_committed_offensive"] != True)  # noqa: E712  (column holds True or NaN)
        & (ev["foul_committed_type"] != "Dive")
    )
    return tackle | interception | challenge | foul


def possession_by_time(ev: pd.DataFrame) -> pd.Series:
    """Share of time in possession, from StatsBomb's possession sequences.

    StatsBomb numbers each possession (column 'possession') and says who had it
    ('possession_team'). A possession's length = last event time - first event time.
    Used only as a comparison for the pass-count method.

    Data quirk: a few 'Ball Receipt*' events have a zeroed timestamp (00:00:00.x in
    the middle of a half), and Half End / substitution events carry the possession
    id of whatever was happening. Either would stretch one possession over a whole
    half, so only on-ball actions are used to measure possession length.
    """
    not_on_ball = {"Ball Receipt*", "Starting XI", "Half Start", "Half End", "Substitution",
                   "Tactical Shift", "Injury Stoppage", "Player On", "Player Off", "Bad Behaviour"}
    ev = ev[~ev["type"].isin(not_on_ball)]
    t = pd.to_timedelta(ev["timestamp"]).dt.total_seconds()
    seq = ev.assign(t=t).groupby(["period", "possession"]).agg(
        team=("possession_team", "first"), start=("t", "min"), end=("t", "max"))
    seconds = (seq["end"] - seq["start"]).groupby(seq["team"]).sum()
    return seconds / seconds.sum() * 100


def team_stats(match: dict, events: pd.DataFrame) -> pd.DataFrame:
    teams = [match["home_team"], match["away_team"]]
    ev = events[events["period"] != SHOOTOUT_PERIOD]  # periods 1-4 only

    passes = ev[ev["type"] == "Pass"]
    shots = ev[ev["type"] == "Shot"]
    goals = goals_by_team(events)
    poss_time = possession_by_time(ev)

    rows = {}
    for team in teams:
        opp = teams[1] if team == teams[0] else teams[0]
        p, s = passes[passes["team"] == team], shots[shots["team"] == team]
        non_pen = s[s["shot_type"] != "Penalty"]

        # Possession by pass-count share: our passes / all passes in the match.
        # LIMITATION: it counts passes, not time. A team that plays many short passes
        # looks more dominant than a team that carries the ball or plays long, and
        # set pieces (throw-ins, goal kicks) count the same as open-play passes.
        # The time-based number below is shown for comparison.
        possession_pct = len(p) / len(passes) * 100

        # PPDA = opponent passes in their own defensive 60% / our defensive actions there.
        # Lower PPDA = we let them make fewer passes before we act = more intense pressing.
        opp_p = passes[passes["team"] == opp]
        opp_passes_zone = int((_x(opp_p["location"]) < PPDA_OPP_MAX_X).sum())
        ours = ev[(ev["team"] == team) & defensive_actions(ev)]
        def_actions_zone = int((_x(ours["location"]) > PPDA_OWN_MIN_X).sum())

        rows[team] = {
            "possession_pct (pass share)": round(possession_pct, 1),
            "possession_pct (time, for comparison)": round(float(poss_time.get(team, 0.0)), 1),
            "shots": len(s),
            "shots_on_target": int(s["shot_outcome"].isin(ON_TARGET).sum()),
            "goals": int(goals.get((team, "match"), 0)),
            "xg": round(float(s["shot_statsbomb_xg"].sum()), 2),
            "penalties": int((s["shot_type"] == "Penalty").sum()),
            "npxg (non-penalty)": round(float(non_pen["shot_statsbomb_xg"].sum()), 2),
            # The chances that EARNED penalties (see chances.py), and npxG + those chances.
            "denied chance xg (penalties)": round(chance_adjusted_xg(events, team)[0], 2),
            "chance-adjusted xg": round(chance_adjusted_xg(events, team)[1], 2),
            "passes_attempted": len(p),
            # A pass is complete when StatsBomb records no outcome; any outcome
            # (Incomplete, Out, Pass Offside, Unknown, ...) means it failed.
            "pass_completion_pct": round(float(p["pass_outcome"].isna().mean()) * 100, 1),
            # No defensive actions in the zone at all -> PPDA is undefined (shown as NaN).
            "ppda": round(opp_passes_zone / def_actions_zone, 2) if def_actions_zone else float("nan"),
            "ppda: opponent passes in zone": opp_passes_zone,
            "ppda: our defensive actions in zone": def_actions_zone,
        }
    # Stats as rows, teams as columns = a side-by-side table.
    # Object-dtype columns keep counts as whole numbers instead of turning every cell into a float.
    return pd.DataFrame({team: pd.Series(stats, dtype=object) for team, stats in rows.items()})


def main() -> None:
    from charts import match_from_argv, output_dir  # only the script needs matplotlib

    match_id = match_from_argv()
    match, events, _ = load(match_id)
    table = team_stats(match, events)
    folder = output_dir(match_id)
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / "team_stats.csv"
    table.to_csv(out, index_label="stat")
    print(f"\n{match['home_team']} vs {match['away_team']}: {match['stage']}, periods 1-4 (no shootout)\n")
    print(table.to_string())
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
