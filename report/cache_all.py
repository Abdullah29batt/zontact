"""Download all 64 matches of the 2022 World Cup into report/data/ for offline use.

    python report/cache_all.py           # skips whatever is already cached
    python report/cache_all.py --force   # re-download everything

Run this once at home on good wifi; afterwards the app needs no internet.
About 95 MB in total (~29 MB events + lineups, ~67 MB StatsBomb 360 frames).
Safe to stop and re-run: it resumes where it stopped. Matches cached before the
360 files were added only get their 360 files downloaded.
"""
from __future__ import annotations

import sys
import time

from chances import MODEL_FILE, fit_location_model
from load_match import download_frames, download_index, download_match, has_frames, is_cached, load_index


def main(force: bool = False) -> None:
    index = download_index() if force else load_index(download=True)
    todo = [m for m in index if force or not is_cached(m["match_id"])]
    # download_match also fetches the 360 frames; these matches only lack the 360 files.
    frames_todo = [m for m in index if m not in todo and not has_frames(m["match_id"])]
    print(f"{len(index)} matches in the index, {len(index) - len(todo)} already cached, {len(todo)} to download, "
          f"{len(frames_todo)} more need only their 360 files.")

    failed = []
    jobs = [(m, download_match, "") for m in todo] + [(m, download_frames, " (360 only)") for m in frames_todo]
    for i, (m, job, what) in enumerate(jobs, 1):
        label = f"{m['stage']}: {m['home_team']} v {m['away_team']}{what}"
        t0 = time.perf_counter()
        try:
            job(m["match_id"])
            print(f"[{i:2}/{len(jobs)}] {label}  ({time.perf_counter() - t0:.1f}s)")
        except Exception as e:  # keep going; report at the end
            failed.append(m["match_id"])
            print(f"[{i:2}/{len(jobs)}] {label}  FAILED: {e}")

    ids = [m["match_id"] for m in load_index(download=False)]
    cached, framed = sum(map(is_cached, ids)), sum(map(has_frames, ids))
    print(f"\nDone: {cached}/{len(index)} matches cached, {framed}/{len(index)} with 360 frames.")
    if cached == len(index) and (jobs or not MODEL_FILE.exists()):
        # Refit the location xG model and the 1v1 value (used for penalties won and own goals).
        print("Location xG model:", fit_location_model()["trained_on"])
    if failed:
        print(f"Failed: {failed}. Run the script again to retry them.")
        sys.exit(1)


if __name__ == "__main__":
    main(force="--force" in sys.argv)
