# data/

No data is committed. Run:

```bash
python data/download_data.py          # add --force to re-download
```

This downloads files from [StatsBomb Open Data](https://github.com/statsbomb/open-data) into `data/raw/`, which is git-ignored:

| File | Used for |
|---|---|
| `matches/11/27.json` | La Liga 2015/16 match list. The first 20 matches form the xG dataset. |
| `events/<match_id>.json` (20 files) | Shots for the xG model |
| `events/22912.json`, `lineups/22912.json` | 2019 Champions League final: shot map and pass network |

If `data/raw/` is missing, `zontact.data` falls back to fetching the same files through `statsbombpy`.

Data © StatsBomb, used under the StatsBomb Public Data User Agreement (see the main README for attribution).
