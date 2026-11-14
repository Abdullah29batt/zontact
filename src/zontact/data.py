"""Load StatsBomb Open Data events.

Reads the JSON files saved by ``data/download_data.py`` when they exist, and
otherwise falls back to fetching them with statsbombpy. Both paths use
statsbombpy's own parser, so the resulting DataFrames are identical.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from statsbombpy import entities, helpers, sb

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"


def _read_json(rel_path: str):
    path = RAW_DIR / rel_path
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def load_match_ids(competition_id: int, season_id: int, n: int | None = None) -> list[int]:
    """Match ids in the order they appear in StatsBomb's matches file."""
    raw = _read_json(f"matches/{competition_id}/{season_id}.json")
    if raw is not None:
        ids = [m["match_id"] for m in raw]
    else:
        ids = sb.matches(competition_id=competition_id, season_id=season_id)["match_id"].tolist()
    return ids[:n] if n else ids


def load_events(match_id: int) -> pd.DataFrame:
    """All events of one match as a flat DataFrame (same columns as ``sb.events``)."""
    raw = _read_json(f"events/{match_id}.json")
    if raw is None:
        return sb.events(match_id=match_id)
    grouped = helpers.filter_and_group_events(entities.events(raw, match_id), {}, "dataframe", True)
    return pd.concat([pd.DataFrame(v) for v in grouped.values()], axis=0, ignore_index=True, sort=True)


def short_name(full_name: str, nickname: str | None = None) -> str:
    """Chart label: nickname if any, else the name without the first name.

    'Virgil van Dijk' -> 'van Dijk'; ('Fábio Henrique Tavares', 'Fabinho') -> 'Fabinho'
    """
    words = (nickname or full_name).split()
    return words[0] if len(words) == 1 else " ".join(words[1:])


def load_player_labels(match_id: int) -> dict[str, str]:
    """{player_name: short chart label} for both teams of a match."""
    raw = _read_json(f"lineups/{match_id}.json")
    if raw is None:
        raw = [{"lineup": df.to_dict("records")} for df in sb.lineups(match_id=match_id).values()]
    return {
        p["player_name"]: short_name(p["player_name"], p.get("player_nickname"))
        for team in raw
        for p in team["lineup"]
    }


def load_shots(match_ids: list[int]) -> pd.DataFrame:
    """Shot events from several matches."""
    shots = [load_events(m).query("type == 'Shot'") for m in match_ids]
    return pd.concat(shots, ignore_index=True)
