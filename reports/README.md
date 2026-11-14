# reports/

Generated outputs that are small enough to commit.

- `xg_metrics.json`: the full xG evaluation (dataset and match ids, held-out and 5-fold CV ROC-AUC, log loss and Brier for the model and for StatsBomb xG). Regenerate it with `python scripts/reproduce_xg.py`. `tests/test_xg.py` checks that the code still produces these exact numbers.

The automated multi-panel match report is **planned** and does not exist yet (see the Roadmap in the main README).
