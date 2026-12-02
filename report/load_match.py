"""Step 1: load the 2022 World Cup final once, cache it, and print an overview.

    python report/load_match.py            # downloads on the first run, then reads the cache
    python report/load_match.py --refresh  # force a fresh download

The other report scripts call `load()` from this file, so the data is only ever
downloaded once. Data: StatsBomb Open Data (free, no login needed).
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import pandas as pd
from statsbombpy import sb

# statsbombpy warns "credentials were not supplied" on every call when using the
# free open data. That is expected, so we silence it.
warnings.filterwarnings("ignore", message="credentials were not supplied")

COMPETITION_ID = 43  # FIFA World Cup
SEASON_ID = 106      # 2022
SHOOTOUT_PERIOD = 5  # StatsBomb periods: 1-2 = halves, 3-4 = extra time, 5 = penalty shootout

DATA_DIR = Path(__file__).resolve().parent / "data"
EVENTS_FILE = DATA_DIR / "events.parquet"   # every on-ball event of the match
MATCH_FILE = DATA_DIR / "match.json"        # id, teams, official score, date
PLAYERS_FILE = DATA_DIR / "players.csv"     # team, full name, common name ("nickname")


# Known problems in StatsBomb's names for this match, fixed by hand:
LABEL_FIXES = {
    "Randal Kolo Muani": "Kolo Muani",  # StatsBomb's nickname is truncated to "Randal Kolo"
    "Enzo Fernandez": "Fernández",      # StatsBomb spells it without the accent
}


def short_name(full_name: str, nickname: str | None) -> str:
    """'Lionel Andrés Messi Cuccittini' (nickname 'Lionel Messi') -> 'Messi'.

    StatsBomb events use full legal names. The lineups file has the common
    name ("nickname"); we drop the first name from it to get a chart label.
    """
    if full_name in LABEL_FIXES:
        return LABEL_FIXES[full_name]
    words = (nickname or full_name).split()
    return words[0] if len(words) == 1 else " ".join(words[1:])


def player_labels(players: pd.DataFrame) -> dict[str, str]:
    """{player_name: label}, unique within each team.

    Argentina's squad has three Martínez (Emiliano, Lautaro, Lisandro). Duplicates
    get a first initial ("E. Martínez"); if that still clashes (Lautaro / Lisandro),
    the full common name is used.
    """
    p = players.copy()
    p["common"] = [k if isinstance(k, str) else n for n, k in zip(p["player_name"], p["player_nickname"])]
    p["label"] = [short_name(n, k if isinstance(k, str) else None)
                  for n, k in zip(p["player_name"], p["player_nickname"])]
    for step in ("initial", "full"):
        dup = p.duplicated(["team", "label"], keep=False)
        if step == "initial":
            p.loc[dup, "label"] = p.loc[dup].apply(lambda r: f"{r['common'][0]}. {r['label']}", axis=1)
        else:
            p.loc[dup, "label"] = p.loc[dup, "common"]
    return dict(zip(p["player_name"], p["label"]))


def _download() -> None:
    # 1) Find the final in the list of all 64 World Cup matches.
    matches = sb.matches(competition_id=COMPETITION_ID, season_id=SEASON_ID)
    final = matches[matches["competition_stage"] == "Final"]
    if len(final) != 1:
        raise RuntimeError(f"expected exactly 1 final, found {len(final)}")
    row = final.iloc[0]
    match = {
        "match_id": int(row["match_id"]),
        "match_date": str(row["match_date"]),
        "home_team": row["home_team"],
        "away_team": row["away_team"],
        "home_score": int(row["home_score"]),  # official score after extra time (no shootout)
        "away_score": int(row["away_score"]),
    }

    # 2) All events of that match: one row per pass, shot, tackle, ...
    events = sb.events(match_id=match["match_id"])

    # 3) Lineups, only to get short player names for chart labels.
    #    We save the raw names; labels are built in load(), so label rules can
    #    change without downloading again.
    lineups = sb.lineups(match_id=match["match_id"])
    players = pd.concat([df.assign(team=team) for team, df in lineups.items()], ignore_index=True)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    events.to_parquet(EVENTS_FILE)  # parquet keeps column types and is ~10x smaller than JSON
    MATCH_FILE.write_text(json.dumps(match, indent=2), encoding="utf-8")
    players[["team", "player_name", "player_nickname"]].to_csv(PLAYERS_FILE, index=False)


def load(refresh: bool = False) -> tuple[dict, pd.DataFrame, dict[str, str]]:
    """Return (match info, events DataFrame, {player_name: label}). Downloads only if not cached."""
    if refresh or not (EVENTS_FILE.exists() and MATCH_FILE.exists() and PLAYERS_FILE.exists()):
        print("Downloading from StatsBomb Open Data ...")
        _download()
    match = json.loads(MATCH_FILE.read_text(encoding="utf-8"))
    events = pd.read_parquet(EVENTS_FILE)
    return match, events, player_labels(pd.read_csv(PLAYERS_FILE))


def goals_by_team(events: pd.DataFrame) -> pd.Series:
    """Goals per team, split into 'match' (periods 1-4) and 'shootout' (period 5)."""
    goals = events[(events["type"] == "Shot") & (events["shot_outcome"] == "Goal")]
    # An own goal is recorded as an "Own Goal For" event for the team that benefits.
    own_goals = events[events["type"] == "Own Goal For"]
    scored = pd.concat([goals, own_goals])
    phase = scored["period"].map(lambda p: "shootout" if p == SHOOTOUT_PERIOD else "match")
    return scored.groupby([scored["team"], phase]).size()


def main() -> None:
    match, events, _ = load(refresh="--refresh" in sys.argv)
    home, away = match["home_team"], match["away_team"]
    goals = goals_by_team(events)

    print(f"\n{home} vs {away}  |  {match['match_date']}  |  match_id {match['match_id']}")
    print(f"Official score (after extra time): {home} {match['home_score']}-{match['away_score']} {away}")
    print(f"Score counted from events (periods 1-4): {home} {goals.get((home, 'match'), 0)}"
          f"-{goals.get((away, 'match'), 0)} {away}")
    print(f"Penalty shootout (period 5): {home} {goals.get((home, 'shootout'), 0)}"
          f"-{goals.get((away, 'shootout'), 0)} {away}")
    print(f"Events: {len(events):,}  (incl. {int((events['period'] == SHOOTOUT_PERIOD).sum())} in the shootout)")

    # Top 15 event types per team, side by side.
    # Rows are event types, columns are teams; sorted by the total of both teams.
    counts = pd.crosstab(events["type"], events["team"])[[home, away]]
    top = counts.loc[counts.sum(axis=1).sort_values(ascending=False).index[:15]]
    print("\nTop 15 event types per team:")
    print(top.to_string())


if __name__ == "__main__":
    main()
