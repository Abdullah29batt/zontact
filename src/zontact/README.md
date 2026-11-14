# zontact package

Reusable code shared by the scripts and tests. Install with `pip install -e .` from the repo root.

| Module | What it does |
|---|---|
| `data.py` | `load_match_ids`, `load_events`, `load_shots`, `load_player_labels`. Reads local JSON from `data/raw/` and falls back to `statsbombpy`. |
| `features.py` | `shot_features`: distance, angle, is_header, is_open_play, goal target, and StatsBomb xG for comparison |
| `xg.py` | `fit` and `evaluate`: logistic regression. Held-out (75/25 stratified) and 5-fold CV metrics (ROC-AUC, log loss, Brier) against StatsBomb xG |
| `plots.py` | `shot_map`, `pass_network`, `xg_map` (mplsoccer). Each returns a matplotlib figure. |

```python
from zontact.data import load_match_ids, load_shots
from zontact.features import shot_features
from zontact.xg import evaluate

df = shot_features(load_shots(load_match_ids(11, 27, 20)))
print(evaluate(df)["holdout"])
```
