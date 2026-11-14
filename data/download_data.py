"""Download the StatsBomb Open Data files ZONTACT uses into data/raw/.

Data: StatsBomb Open Data (https://github.com/statsbomb/open-data).
Raw JSON is NOT committed to this repo; run this script instead:

    python data/download_data.py

It fetches:
  * matches for La Liga 2015/16 (competition 11, season 27)
  * events for the first 20 matches in that file (the xG training set)
  * events + lineups for the 2019 Champions League final, Tottenham vs Liverpool (match 22912)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import requests

BASE_URL = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
RAW_DIR = Path(__file__).resolve().parent / "raw"

XG_COMPETITION_ID = 11  # La Liga
XG_SEASON_ID = 27  # 2015/2016
XG_N_MATCHES = 20
DEMO_MATCH_ID = 22912  # Champions League final 2019


def _fetch(rel_path: str, force: bool = False) -> list | dict:
    out = RAW_DIR / rel_path
    if out.exists() and not force:
        return json.loads(out.read_text(encoding="utf-8"))
    out.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(f"{BASE_URL}/{rel_path}", timeout=60)
    resp.raise_for_status()
    out.write_bytes(resp.content)
    print(f"  downloaded {rel_path}")
    return resp.json()


def main(force: bool = False) -> None:
    print(f"Saving StatsBomb Open Data to {RAW_DIR}")
    matches = _fetch(f"matches/{XG_COMPETITION_ID}/{XG_SEASON_ID}.json", force)
    match_ids = [m["match_id"] for m in matches[:XG_N_MATCHES]] + [DEMO_MATCH_ID]
    for match_id in match_ids:
        _fetch(f"events/{match_id}.json", force)
    _fetch(f"lineups/{DEMO_MATCH_ID}.json", force)  # player nicknames for chart labels
    print(f"Done: 1 matches file, {len(match_ids)} event files, 1 lineups file.")


if __name__ == "__main__":
    main(force="--force" in sys.argv)
