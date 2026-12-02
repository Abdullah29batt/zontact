"""Load any 2022 World Cup match from a local cache (downloading it if allowed).

    python report/load_match.py                # overview of the final
    python report/load_match.py 3869486        # overview of any match id
    python report/load_match.py --refresh      # force a fresh download

Cache layout (report/data/, git-ignored):
    matches.json              all 64 matches: id, stage, teams, score, date (+ shootout score)
    events/<match_id>.parquet every on-ball event of one match
    lineups/<match_id>.csv    team, full name, common name ("nickname") per player
    three_sixty/<match_id>.parquet          StatsBomb 360: every player visible in each event's frame
    three_sixty/<match_id>_visible.parquet  the part of the pitch the camera saw for each event

report/cache_all.py fills the whole cache in one go (for offline use). The app
only ever reads the cache; the scripts may download a missing match. The 360 files
are optional: a match without them still loads, and the code that uses them
(chances.py) falls back and says so.
Data: StatsBomb Open Data (free, no login needed).
"""
from __future__ import annotations

import json
import sys
import unicodedata
import warnings
from pathlib import Path

import pandas as pd

# statsbombpy warns "credentials were not supplied" on every call when using the
# free open data. That is expected, so we silence it.
warnings.filterwarnings("ignore", message="credentials were not supplied")

COMPETITION_ID = 43  # FIFA World Cup
SEASON_ID = 106      # 2022
SHOOTOUT_PERIOD = 5  # StatsBomb periods: 1-2 = halves, 3-4 = extra time, 5 = penalty shootout

DATA_DIR = Path(__file__).resolve().parent / "data"
INDEX_FILE = DATA_DIR / "matches.json"
EVENTS_DIR = DATA_DIR / "events"
LINEUPS_DIR = DATA_DIR / "lineups"
FRAMES_DIR = DATA_DIR / "three_sixty"

# Order of stages in the app's match selector.
STAGE_ORDER = ["Group Stage", "Round of 16", "Quarter-finals", "Semi-finals", "3rd Place Final", "Final"]

# Teams whose players' common names put the family name first ("Son Heung-Min").
# StatsBomb's nickname for them is inconsistent (sometimes missing, sometimes
# "Min Jae Kim"), but the full name is always in Western order ("Heung-Min Son"),
# so their chart label is the last word of the full name.
FAMILY_NAME_FIRST = {"South Korea"}

# Known problems in StatsBomb's names, fixed by hand:
LABEL_FIXES = {
    "Randal Kolo Muani": "Kolo Muani",  # StatsBomb's nickname is truncated to "Randal Kolo"
    "Enzo Fernandez": "Fernández",      # StatsBomb spells it without the accent
}


# statsbombpy only creates a column if some event in that match uses it (a match
# without an offensive foul has no 'foul_committed_offensive' column). Every
# column the report reads is listed here and added as empty if it's missing.
REQUIRED_COLUMNS = [
    "index", "period", "minute", "second", "timestamp", "type", "team", "player", "location",
    "possession", "possession_team", "pass_outcome", "pass_recipient", "pass_type",
    "shot_outcome", "shot_type", "shot_statsbomb_xg", "duel_type", "foul_committed_offensive",
    "foul_committed_type", "foul_committed_card", "bad_behaviour_card",
]


class MatchNotCached(Exception):
    """Raised when a match is needed offline but isn't in report/data/."""


# ── Paths and cache checks ───────────────────────────────────────────────────
def events_file(match_id: int) -> Path:
    return EVENTS_DIR / f"{match_id}.parquet"


def lineups_file(match_id: int) -> Path:
    return LINEUPS_DIR / f"{match_id}.csv"


def frames_file(match_id: int) -> Path:
    return FRAMES_DIR / f"{match_id}.parquet"


def visible_file(match_id: int) -> Path:
    return FRAMES_DIR / f"{match_id}_visible.parquet"


def has_frames(match_id: int) -> bool:
    return frames_file(match_id).exists() and visible_file(match_id).exists()


def is_cached(match_id: int) -> bool:
    return events_file(match_id).exists() and lineups_file(match_id).exists()


# ── Downloading ──────────────────────────────────────────────────────────────
def download_index() -> list[dict]:
    """Fetch the list of all 64 matches and save it as matches.json."""
    from statsbombpy import sb  # imported here so offline use never needs the network library

    m = sb.matches(competition_id=COMPETITION_ID, season_id=SEASON_ID)
    m = m.sort_values(["match_date", "kick_off"])
    index = [{
        "match_id": int(r.match_id),
        "stage": r.competition_stage,
        "match_date": str(r.match_date),
        "kick_off": str(r.kick_off)[:5],
        "home_team": r.home_team,
        "away_team": r.away_team,
        "home_score": int(r.home_score),  # official score incl. extra time, excl. shootout
        "away_score": int(r.away_score),
        "stadium": r.stadium,
    } for r in m.itertuples()]
    _save_index(index)
    return index


def download_match(match_id: int) -> None:
    """Fetch one match's events and lineups into the cache."""
    from statsbombpy import sb

    events = sb.events(match_id=match_id)
    lineups = sb.lineups(match_id=match_id)
    players = pd.concat([df.assign(team=team) for team, df in lineups.items()], ignore_index=True)

    EVENTS_DIR.mkdir(parents=True, exist_ok=True)
    LINEUPS_DIR.mkdir(parents=True, exist_ok=True)
    events.to_parquet(events_file(match_id))  # parquet keeps column types and is ~10x smaller than JSON
    players[["team", "player_name", "player_nickname"]].to_csv(lineups_file(match_id), index=False)

    # Store the shootout score in the index, so the match list can show it without loading events.
    index = load_index(download=False)
    for row in index:
        if row["match_id"] == match_id:
            row["shootout"] = shootout_score(events, row["home_team"], row["away_team"])
    _save_index(index)

    try:
        download_frames(match_id)
    except Exception as e:  # 360 data is optional; the match still works without it
        print(f"  no StatsBomb 360 data for match {match_id}: {e}")


def download_frames(match_id: int) -> None:
    """Fetch one match's StatsBomb 360 freeze frames into the cache.

    Each frame lists the players the broadcast camera could see at that event:
    teammate (same team as the event's player), actor (the event's player),
    keeper, and location. statsbombpy's DataFrame format fails on this pandas
    version (duplicate index), so the raw records are flattened here.
    """
    from statsbombpy import sb

    frames = sb.frames(match_id=match_id, fmt="dict")
    players = pd.DataFrame([{
        "event_uuid": f["event_uuid"], "teammate": p["teammate"], "actor": p["actor"], "keeper": p["keeper"],
        "x": float(p["location"][0]), "y": float(p["location"][1]),
    } for f in frames for p in f["freeze_frame"]])
    visible = pd.DataFrame({"event_uuid": [f["event_uuid"] for f in frames],
                            "visible_area": [[float(v) for v in f["visible_area"]] for f in frames]})
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    players.to_parquet(frames_file(match_id))
    visible.to_parquet(visible_file(match_id))


def _save_index(index: list[dict]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    INDEX_FILE.write_text(json.dumps(index, indent=1, ensure_ascii=False), encoding="utf-8")


# ── Loading ──────────────────────────────────────────────────────────────────
def load_index(download: bool = True) -> list[dict]:
    """All 64 matches (from the cache; downloaded first if missing and allowed)."""
    if INDEX_FILE.exists():
        return json.loads(INDEX_FILE.read_text(encoding="utf-8"))
    if not download:
        raise MatchNotCached("No match list cached. Run: python report/cache_all.py")
    return download_index()


def match_info(match_id: int, download: bool = True) -> dict:
    for row in load_index(download):
        if row["match_id"] == match_id:
            return row
    raise KeyError(f"match {match_id} is not a 2022 World Cup match")


def final_match_id(download: bool = True) -> int:
    """The final's match id, looked up by stage rather than hardcoded."""
    finals = [r for r in load_index(download) if r["stage"] == "Final"]
    if len(finals) != 1:
        raise RuntimeError(f"expected exactly 1 final, found {len(finals)}")
    return finals[0]["match_id"]


def load(match_id: int | None = None, download: bool = True,
         refresh: bool = False) -> tuple[dict, pd.DataFrame, dict[str, str]]:
    """Return (match info, events DataFrame, {player_name: label}) for one match.

    match_id=None means the final. With download=False (the app), a match that isn't
    cached raises MatchNotCached instead of touching the network.
    """
    if match_id is None:
        match_id = final_match_id(download)
    if refresh or not is_cached(match_id):
        if not download:
            raise MatchNotCached(f"Match {match_id} is not cached. Run: python report/cache_all.py")
        print(f"Downloading match {match_id} from StatsBomb Open Data ...")
        load_index(download=True)  # make sure the index exists before adding to it
        download_match(match_id)
    match = match_info(match_id, download)
    events = pd.read_parquet(events_file(match_id))
    for col in REQUIRED_COLUMNS:
        if col not in events:
            events[col] = pd.Series(None, index=events.index, dtype=object)
    labels = player_labels(pd.read_csv(lineups_file(match_id)))
    return match, events, labels


def load_frames(match_id: int) -> tuple[pd.DataFrame, dict[str, list[float]]] | None:
    """(players per frame, {event id: visible-area polygon}) from the cache, or None.

    Never downloads: the app calls this offline. None means no 360 data is cached.
    """
    if not has_frames(match_id):
        return None
    visible = pd.read_parquet(visible_file(match_id))
    return (pd.read_parquet(frames_file(match_id)),
            {u: list(a) for u, a in zip(visible["event_uuid"], visible["visible_area"])})


# ── Names ────────────────────────────────────────────────────────────────────
def short_name(full_name: str, nickname: str | None, family_first: bool = False) -> str:
    """'Lionel Andrés Messi Cuccittini' (nickname 'Lionel Messi') -> 'Messi'.

    StatsBomb events use full legal names. The lineups file has the common
    name ("nickname"); we drop the first name from it to get a chart label.
    For family-name-first teams the label is the family name, the last word of the
    full name: 'Heung-Min Son' -> 'Son'.
    """
    if full_name in LABEL_FIXES:
        return LABEL_FIXES[full_name]
    if family_first:
        return full_name.split()[-1]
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
    family_first = p["team"].isin(FAMILY_NAME_FIRST)
    p["label"] = [short_name(n, k if isinstance(k, str) else None, ff)
                  for n, k, ff in zip(p["player_name"], p["player_nickname"], family_first)]
    # Compare labels ignoring accents and case: StatsBomb writes Lucas "Hernandez" but
    # Theo "Hernández", which are the same name on a chart.
    def plain(s: str) -> str:
        return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)).casefold()

    for step in ("initial", "full"):
        dup = p.assign(key=p["label"].map(plain)).duplicated(["team", "key"], keep=False)
        if step == "initial":
            # An initial helps "E. Martínez", but not family-name-first players (two Hwangs
            # would both be "H. Hwang"), so those go straight to their full common name.
            initial = dup & ~family_first
            p.loc[initial, "label"] = p.loc[initial].apply(lambda r: f"{r['common'][0]}. {r['label']}", axis=1)
            p.loc[dup & family_first, "label"] = p.loc[dup & family_first, "common"]
        else:
            p.loc[dup, "label"] = p.loc[dup, "common"]
    return dict(zip(p["player_name"], p["label"]))


# ── Goals ────────────────────────────────────────────────────────────────────
def goals_by_team(events: pd.DataFrame) -> pd.Series:
    """Goals per team, split into 'match' (periods 1-4) and 'shootout' (period 5)."""
    goals = events[(events["type"] == "Shot") & (events["shot_outcome"] == "Goal")]
    # An own goal is recorded as an "Own Goal For" event for the team that benefits.
    own_goals = events[events["type"] == "Own Goal For"]
    scored = pd.concat([goals, own_goals])
    phase = scored["period"].map(lambda p: "shootout" if p == SHOOTOUT_PERIOD else "match")
    return scored.groupby([scored["team"], phase]).size()


def shootout_score(events: pd.DataFrame, home: str, away: str) -> list[int] | None:
    """[home, away] penalties scored in the shootout, or None if there was none."""
    if not (events["period"] == SHOOTOUT_PERIOD).any():
        return None
    g = goals_by_team(events)
    return [int(g.get((home, "shootout"), 0)), int(g.get((away, "shootout"), 0))]


# ── Script ───────────────────────────────────────────────────────────────────
def overview(match: dict, events: pd.DataFrame) -> None:
    home, away = match["home_team"], match["away_team"]
    goals = goals_by_team(events)
    print(f"\n{home} vs {away}  |  {match['stage']}  |  {match['match_date']}  |  match_id {match['match_id']}")
    print(f"Official score: {home} {match['home_score']}-{match['away_score']} {away}")
    print(f"Score counted from events (periods 1-4): {home} {goals.get((home, 'match'), 0)}"
          f"-{goals.get((away, 'match'), 0)} {away}")
    so = shootout_score(events, home, away)
    if so:
        print(f"Penalty shootout (period 5): {home} {so[0]}-{so[1]} {away}")
    print(f"Events: {len(events):,}")

    # Top 15 event types, both teams side by side, sorted by the total of both.
    counts = pd.crosstab(events["type"], events["team"])[[home, away]]
    top = counts.loc[counts.sum(axis=1).sort_values(ascending=False).index[:15]]
    print("\nTop 15 event types per team:")
    print(top.to_string())


def main() -> None:
    ids = [int(a) for a in sys.argv[1:] if a.isdigit()]
    match, events, _ = load(ids[0] if ids else None, refresh="--refresh" in sys.argv)
    overview(match, events)


if __name__ == "__main__":
    main()
