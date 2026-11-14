import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from zontact.xg import evaluate

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def _synthetic(n=400, seed=0):
    rng = np.random.default_rng(seed)
    distance = rng.uniform(5, 35, n)
    p = 1 / (1 + np.exp(0.2 * (distance - 10)))
    goal = rng.binomial(1, p)
    return pd.DataFrame({
        "distance": distance,
        "angle": rng.uniform(0, 80, n),
        "is_header": rng.binomial(1, 0.15, n),
        "is_open_play": rng.binomial(1, 0.9, n),
        "goal": goal,
        "statsbomb_xg": np.clip(p + rng.normal(0, 0.05, n), 0.01, 0.99),
    })


def test_evaluate_structure_and_ranges():
    res = evaluate(_synthetic())
    assert res["holdout"]["n_train"] + res["holdout"]["n_test"] == res["data"]["shots"]
    for block in (res["holdout"], res["cv"]):
        for who in ("model", "statsbomb_xg"):
            s = block[who]
            assert 0.5 < s["roc_auc"] <= 1.0
            assert s["log_loss"] > 0 and 0 < s["brier"] < 0.25


@pytest.mark.skipif(not (RAW / "matches" / "11" / "27.json").exists(),
                    reason="run `python data/download_data.py` first")
def test_reproduces_published_numbers():
    """The numbers in README.md / reports/xg_metrics.json must come out of the code."""
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from reproduce_xg import main

    published = json.loads((ROOT / "reports" / "xg_metrics.json").read_text(encoding="utf-8"))
    res = main()
    assert res["data"] == published["data"] == {"shots": 490, "goals": 65, "goal_rate": 0.1327}
    assert res["holdout"] == published["holdout"]
    assert res["cv"] == published["cv"]
