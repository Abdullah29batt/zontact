"""Download all 64 matches of the 2022 World Cup into report/data/ for offline use.

    python report/cache_all.py           # skips matches that are already cached
    python report/cache_all.py --force   # re-download everything

Run this once at home on good wifi; afterwards the app needs no internet.
About 35 MB in total. Safe to stop and re-run: it resumes where it stopped.
"""
from __future__ import annotations

import sys
import time

from chances import MODEL_FILE, fit_location_model
from load_match import download_index, download_match, is_cached, load_index


def main(force: bool = False) -> None:
    index = download_index() if force else load_index(download=True)
    todo = [m for m in index if force or not is_cached(m["match_id"])]
    print(f"{len(index)} matches in the index, {len(index) - len(todo)} already cached, {len(todo)} to download.")

    failed = []
    for i, m in enumerate(todo, 1):
        label = f"{m['stage']}: {m['home_team']} v {m['away_team']}"
        t0 = time.perf_counter()
        try:
            download_match(m["match_id"])
            print(f"[{i:2}/{len(todo)}] {label}  ({time.perf_counter() - t0:.1f}s)")
        except Exception as e:  # keep going; report at the end
            failed.append(m["match_id"])
            print(f"[{i:2}/{len(todo)}] {label}  FAILED: {e}")

    cached = sum(is_cached(m["match_id"]) for m in load_index(download=False))
    print(f"\nDone: {cached}/{len(index)} matches cached.")
    if cached == len(index) and (todo or not MODEL_FILE.exists()):
        # Refit the location xG model (used for penalties won and own goals) on all matches.
        print("Location xG model:", fit_location_model()["trained_on"])
    if failed:
        print(f"Failed: {failed}. Run the script again to retry them.")
        sys.exit(1)


if __name__ == "__main__":
    main(force="--force" in sys.argv)
