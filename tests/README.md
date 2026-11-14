# tests/

```bash
pytest
```

- `test_features.py`: feature geometry (distance and angle on known points), flags, and player label shortening. No network needed.
- `test_xg.py`: evaluation on synthetic data, plus a **regression test** that re-runs `scripts/reproduce_xg.py` and checks that the result equals `reports/xg_metrics.json` exactly. It is skipped until `python data/download_data.py` has been run.
