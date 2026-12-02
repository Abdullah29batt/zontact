# ZONTACT

**Football analytics for clubs that don't have an analytics department yet.**

Most Egyptian and MENA clubs make recruitment and match decisions with little or no data
analysis. Event data, expected-goals models and tactical visualisations are standard in
Europe's top leagues but rare in the region. ZONTACT is my solo project to build that toolkit
step by step, starting with the core building blocks on public data:

- an **expected-goals (xG) model** trained on StatsBomb event data and evaluated against StatsBomb's own xG,
- **shot maps** and **pass networks** generated from match events,
- a **match report** for the 2022 World Cup final: team stats with PPDA, shot map, xG flow, pass networks, defensive heatmaps and an xG-based win-probability simulation,
- a small, tested Python package (`src/zontact`) so every number and chart in this README can be reproduced with one command.

> **Status:** early stage. Everything under [Done](#done) runs and is tested. Everything under
> [Planned](#roadmap) is not built yet. The current analysis uses StatsBomb Open Data from
> European competitions. It does not use Egyptian or MENA league data yet.

---

## Results

### xG model

| | |
|---|---|
| **Data** | StatsBomb Open Data, La Liga 2015/16: the first 20 matches in StatsBomb's matches file ([ids](reports/xg_metrics.json)) |
| **Sample** | 490 shots, 65 goals (13.3% goal rate), including 17 free kicks and 5 penalties |
| **Model** | Logistic regression (scikit-learn defaults) |
| **Features (4)** | distance to goal centre, angle to the goal's centre line, header (0/1), open play (0/1) |
| **Split** | 1) stratified 75/25 train/test split (367 / 123 shots, `random_state=42`); 2) stratified 5-fold cross-validation on all 490 shots |

| Evaluation | ZONTACT xG: ROC-AUC | ZONTACT xG: log loss | StatsBomb xG: ROC-AUC | StatsBomb xG: log loss |
|---|---|---|---|---|
| Held-out test set (123 shots, 16 goals) | **0.825** | **0.314** | 0.831 | 0.319 |
| 5-fold CV, out-of-fold (490 shots) | **0.813** | **0.309** | 0.856 | 0.289 |

StatsBomb's xG is a pre-computed value for each shot, so it involves no training. It is scored on exactly the same shots as the model. Brier scores are in [`reports/xg_metrics.json`](reports/xg_metrics.json).

**How to read this:**
- On the held-out test set, four simple features reach a ROC-AUC close to StatsBomb's commercial model.
  The test set is small, though: a paired bootstrap of the AUC difference gives a 95% interval of about −0.09 to +0.08.
  On this sample the two models are statistically indistinguishable. That doesn't mean they're equally good.
- Cross-validation uses every shot and gives the more stable picture. There StatsBomb's xG is clearly better (0.856 vs 0.813 AUC),
  which is expected: StatsBomb's model uses far more context (defender and goalkeeper positions, shot technique, assist type).

### Why ROC-AUC and log loss, not accuracy

Goals are rare: only 13% of these shots were scored. A "model" that predicts *no goal* for every
shot is 87% accurate and completely useless. xG is a **probability**, so it needs to be judged as one:

- **ROC-AUC** asks: *does the model rank shots correctly?* It is the probability that a random goal gets a higher xG than a random miss
  (0.5 = coin flip, 1.0 = perfect). It doesn't depend on the class imbalance or on a decision threshold.
- **Log loss** asks: *are the probabilities themselves right?* It heavily penalises confident wrong predictions,
  such as an xG of 0.9 on a miss. That matters because xG values are summed into match and season totals, so they need to be calibrated, not just ranked.

### Charts

| Shot map: 2019 Champions League final | Liverpool pass network: same match, first half |
|---|---|
| ![Shot map](docs/images/shot_map.jpg) | ![Pass network](docs/images/pass_network.jpg) |

![xG map](docs/images/xg_map.jpg)

*xG map: each of the 490 La Liga shots coloured by the model's xG. For this illustration the model is fitted on all shots. The evaluation numbers above come only from held-out predictions.*

---

## Match report: 2022 World Cup final, Argentina 3–3 France

A match report built from StatsBomb event data (match 3869685) by six scripts in [`report/`](report/).
Every number below is printed by those scripts. All stats cover periods 1–4 (90 minutes plus extra time) and exclude the penalty shootout, which Argentina won 4–2.

| | Argentina | France |
|---|---|---|
| Goals | 3 | 3 |
| Shots (on target) | 20 (10) | 10 (5) |
| xG / non-penalty xG | 2.76 / 1.97 | 2.27 / 0.71 |
| Possession (pass share / time) | 54.9% / 54.6% | 45.1% / 45.4% |
| Passes, completion | 693, 80.8% | 570, 76.1% |
| Completed passes, kick-off to 41' (same window) | 233 (5.75 / min) | 116 (2.86 / min) |
| PPDA (lower = more pressing) | 9.77 | 12.03 |
| Defensive actions in the opponent's half | 38% of 90 | 41% of 73 |
| **Simulated result, non-penalty xG** (100,000 runs) | **70% win** | **10% win** (draw 20%) |
| **Simulated result, all xG incl. penalties** | **49% win** | **27% win** (draw 24%) |

**Key findings:**
- **France didn't shoot for 67 minutes.** Their first shot came in the 68th minute, and before Mbappé's 80th-minute penalty they had 0.15 xG. Two penalties make up 69% of France's xG.
- **On open-play chances Argentina were the clearly better team.** In the non-penalty simulation they win 70% of matches and France 10%. Including penalties narrows that to 49% vs 27%, and the real 3–3 comes up in 8% of runs.
- **Argentina had twice France's passing rate before France's first change.** From kick-off to Deschamps' double substitution at 41' (Dembélé and Giroud off, 40.5 minutes of play), Argentina completed 233 passes to France's 116: 5.75 vs 2.86 per minute. Over each team's own window up to its first substitution, the rates are 4.44 per minute for Argentina (until 64', 71.4 minutes of play including first-half stoppage time) and 2.86 for France.
- **Argentina defended more often relative to France's passing; France defended slightly higher.** Argentina's lower PPDA (9.77 vs 12.03) means more defensive actions per opponent pass in the pressing zone. France made fewer defensive actions (73 vs 90), but a slightly higher share of them in the opponent's half (41% vs 38%).

| Shot map | xG flow |
|---|---|
| ![Shot map](docs/images/report/shot_map.png) | ![xG flow](docs/images/report/xg_flow.png) |

![Pass networks](docs/images/report/pass_networks.png)

| Defensive actions | Simulated scorelines |
|---|---|
| ![Defensive heatmaps](docs/images/report/pressing.png) | ![Win probability](docs/images/report/win_probability.png) |

*README images are 150 dpi copies in `docs/images/report/`; full 200 dpi versions are in `report/output/`.*

**Method notes:**
- **PPDA:** opponent passes in their own defensive 60%, divided by our tackles, interceptions, challenges and fouls in that zone. Pressures are excluded.
- **Pass networks:** completed passes only, up to each team's first substitution.
- **Simulation:** treats each shot as an independent coin flip weighted by its xG. That ignores rebounds, game state and finishing skill (see the comments in [`report/win_probability.py`](report/win_probability.py)).

---

## Architecture

```mermaid
flowchart LR
    subgraph done["Done"]
        A[StatsBomb Open Data<br/>events JSON] --> B[Loading, cleaning<br/>& feature engineering]
        B --> C[xG model<br/>logistic regression]
        B --> D[Visualisations<br/>shot map, pass network]
        C --> E[xG map +<br/>evaluation report]
        B --> M[Match report<br/>2022 WC final]
    end
    subgraph planned["Planned (not built yet)"]
        F[Automated report<br/>for any match]
        V[Match video] --> Y[YOLOv8<br/>player & ball detection]
        Y --> T[ByteTrack<br/>player IDs across frames]
        T --> H[Pitch homography<br/>pixels to pitch coordinates]
    end
    M -.-> F
    H -.-> B

    classDef todo stroke-dasharray: 5 5
    class F,V,Y,T,H todo
```

---

## Roadmap

### Done
- [x] StatsBomb Open Data download script and loader (`data/download_data.py`, `src/zontact/data.py`)
- [x] Shot feature engineering: distance, angle, header, open play (`src/zontact/features.py`)
- [x] Logistic-regression xG model with held-out and cross-validated evaluation against StatsBomb xG (`src/zontact/xg.py`)
- [x] Shot map, pass network and xG map (`src/zontact/plots.py`)
- [x] One-command reproduction of all numbers and charts, plus unit and regression tests
- [x] Match report for the 2022 World Cup final (`report/`): team stats incl. PPDA, shot map, xG flow, pass networks, defensive heatmaps, Monte Carlo win probability

### Planned
None of these exist in the repo yet.
- [ ] **Automated match report:** run the `report/` pipeline for any match id and export it as a single multi-panel PDF/HTML
- [ ] **Video tracking:** YOLOv8 player/ball detection, then ByteTrack for consistent player IDs, then pitch homography to map pixels onto pitch coordinates
- [ ] **PostgreSQL star schema:** fact tables (events, shots, passes) and dimension tables (players, teams, matches)
- [ ] **Power BI dashboard** on top of the star schema
- [ ] **MLflow** experiment tracking for the xG model (and calibration checks)
- [ ] **Arabic/English LLM analyst agent** that answers questions about matches and players

---

## Tech stack

| Area | Tools |
|---|---|
| Language | Python 3.14 |
| Data | [StatsBomb Open Data](https://github.com/statsbomb/open-data), `statsbombpy`, pandas, NumPy, pyarrow (parquet cache) |
| Modelling | scikit-learn (logistic regression, stratified split and CV, ROC-AUC, log loss, Brier), NumPy Monte Carlo simulation |
| Visualisation | matplotlib, `mplsoccer` |
| Quality | pytest (unit tests and a regression test that re-derives the published numbers) |

## Folder structure

```
zontact/
├── data/
│   └── download_data.py      # fetches StatsBomb Open Data into data/raw/ (git-ignored)
├── src/zontact/              # reusable package
│   ├── data.py               #   load matches, events, shots, player labels
│   ├── features.py           #   xG shot features
│   ├── xg.py                 #   model + evaluation
│   └── plots.py              #   shot map, pass network, xG map
├── scripts/
│   ├── reproduce_xg.py       # -> reports/xg_metrics.json
│   └── make_figures.py       # -> docs/images/*.jpg
├── report/                   # match report: 2022 World Cup final
│   ├── load_match.py         #   download once, cache to report/data/ (git-ignored), overview
│   ├── team_stats.py         #   possession, shots, xG, passing, PPDA -> output/team_stats.csv
│   ├── charts.py             #   shot map + xG flow (and the shared colour theme)
│   ├── pass_networks.py      #   pass networks until each team's first substitution
│   ├── pressing.py           #   defensive-action heatmaps
│   ├── win_probability.py    #   Monte Carlo on xG
│   └── output/               #   CSV + PNG charts (200 dpi; 150 dpi copies in docs/images/report/)
├── reports/xg_metrics.json   # xG model evaluation output
├── docs/images/              # README charts (report/ = match report copies)
├── tests/                    # pytest
├── Makefile
├── LICENSE                   # MIT
├── pyproject.toml
└── requirements.txt          # pinned versions
```

## How to run

```bash
git clone https://github.com/Abdullah29batt/zontact.git
cd zontact
python -m venv venv
# Windows: venv\Scripts\activate    macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
pip install -e .

python data/download_data.py      # 23 JSON files (~60 MB) from StatsBomb Open Data
python scripts/reproduce_xg.py    # prints the results table, writes reports/xg_metrics.json
python scripts/make_figures.py    # regenerates docs/images/
pytest                            # 8 tests

# Match report (2022 World Cup final); the first script downloads and caches the match
python report/load_match.py
python report/team_stats.py
python report/charts.py
python report/pass_networks.py
python report/pressing.py
python report/win_probability.py
```

With `make` installed: `make all`, or `make xg`, `make figures`, `make test`.

## Limitations
- Small sample: 490 shots from 20 matches of one season. The held-out test set has only 16 goals.
- Four features only. There is no information on defenders, goalkeeper position or assist type (StatsBomb freeze frames are not used yet).
- Penalties and free kicks are pooled with open-play shots and separated only by the `is_open_play` flag.
- The data comes from La Liga, the Champions League and the 2022 World Cup, not yet from Egyptian/MENA competitions.
- The match report covers one match. Turning it into a pipeline that works for any match id is planned.

## Data & attribution

<a href="https://statsbomb.com"><img src="docs/images/statsbomb_logo.png" alt="StatsBomb" width="220"></a>

All match data comes from **[StatsBomb Open Data](https://github.com/statsbomb/open-data)** and is used under the
StatsBomb Public Data User Agreement, which requires any published analysis to credit StatsBomb with its logo.
Raw data is not redistributed in this repository. Download it with `data/download_data.py`.

## Licence

Code: [MIT](LICENSE). The StatsBomb data is not covered by this licence; it remains subject to the StatsBomb Public Data User Agreement.

## Author

Abdullah Mohammed Ibrahim, solo project. [GitHub: Abdullah29batt](https://github.com/Abdullah29batt)
