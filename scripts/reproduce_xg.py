"""Reproduce the xG evaluation and write reports/xg_metrics.json.

    python data/download_data.py   # once
    python scripts/reproduce_xg.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from zontact.data import load_match_ids, load_shots  # noqa: E402
from zontact.features import shot_features  # noqa: E402
from zontact.xg import evaluate  # noqa: E402

COMPETITION_ID, SEASON_ID, N_MATCHES = 11, 27, 20  # La Liga 2015/16, first 20 matches


def main() -> dict:
    match_ids = load_match_ids(COMPETITION_ID, SEASON_ID, N_MATCHES)
    df = shot_features(load_shots(match_ids))
    results = {
        "dataset": {
            "source": "StatsBomb Open Data",
            "competition": "La Liga 2015/16 (competition_id=11, season_id=27)",
            "matches": "first 20 matches in the StatsBomb matches file",
            "match_ids": match_ids,
        },
        **evaluate(df),
    }
    out = ROOT / "reports" / "xg_metrics.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    d, h, cv = results["data"], results["holdout"], results["cv"]
    print(f"Shots: {d['shots']}  goals: {d['goals']}  goal rate: {d['goal_rate']:.1%}")
    print(f"Held-out test ({h['n_test']} shots):  "
          f"model AUC {h['model']['roc_auc']:.3f} / log loss {h['model']['log_loss']:.3f}   "
          f"StatsBomb AUC {h['statsbomb_xg']['roc_auc']:.3f} / log loss {h['statsbomb_xg']['log_loss']:.3f}")
    print(f"{cv['folds']}-fold CV (all shots):    "
          f"model AUC {cv['model']['roc_auc']:.3f} / log loss {cv['model']['log_loss']:.3f}   "
          f"StatsBomb AUC {cv['statsbomb_xg']['roc_auc']:.3f} / log loss {cv['statsbomb_xg']['log_loss']:.3f}")
    print(f"Saved {out.relative_to(ROOT)}")
    return results


if __name__ == "__main__":
    main()
