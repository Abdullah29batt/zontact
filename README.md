# ZONTACT

**Football analytics for clubs that don't have an analytics department yet.**

Most Egyptian and MENA clubs make recruitment and match decisions with little or no data
analysis. Event data, expected-goals models and tactical visualisations are standard in
Europe's top leagues but rare in the region. ZONTACT is my solo project to build that toolkit
step by step, starting with the core building blocks on public data:

- an **expected-goals (xG) model** trained on StatsBomb event data and evaluated against StatsBomb's own xG,
- **shot maps** and **pass networks** generated from match events,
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

## Architecture

```mermaid
flowchart LR
    subgraph done["Done"]
        A[StatsBomb Open Data<br/>events JSON] --> B[Loading, cleaning<br/>& feature engineering]
        B --> C[xG model<br/>logistic regression]
        B --> D[Visualisations<br/>shot map, pass network]
        C --> E[xG map +<br/>evaluation report]
    end
    subgraph planned["Planned (not built yet)"]
        F[Automated<br/>match report]
        V[Match video] --> Y[YOLOv8<br/>player & ball detection]
        Y --> T[ByteTrack<br/>player IDs across frames]
        T --> H[Pitch homography<br/>pixels to pitch coordinates]
    end
    C -.-> F
    D -.-> F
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

### Planned
None of these exist in the repo yet.
- [ ] **Automated match report:** a multi-panel PDF/HTML report per match combining the charts and xG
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
| Data | [StatsBomb Open Data](https://github.com/statsbomb/open-data), `statsbombpy`, pandas, NumPy |
| Modelling | scikit-learn (logistic regression, stratified split and CV, ROC-AUC, log loss, Brier) |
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
├── reports/xg_metrics.json   # evaluation output (sample report)
├── docs/images/              # README charts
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
```

With `make` installed: `make all`, or `make xg`, `make figures`, `make test`.

## Limitations
- Small sample: 490 shots from 20 matches of one season. The held-out test set has only 16 goals.
- Four features only. There is no information on defenders, goalkeeper position or assist type (StatsBomb freeze frames are not used yet).
- Penalties and free kicks are pooled with open-play shots and separated only by the `is_open_play` flag.
- The data is European (La Liga, Champions League), not yet from Egyptian/MENA competitions.

## Data & attribution

<a href="https://statsbomb.com"><img src="docs/images/statsbomb_logo.png" alt="StatsBomb" width="220"></a>

All match data comes from **[StatsBomb Open Data](https://github.com/statsbomb/open-data)** and is used under the
StatsBomb Public Data User Agreement, which requires any published analysis to credit StatsBomb with its logo.
Raw data is not redistributed in this repository. Download it with `data/download_data.py`.

## Licence

Code: [MIT](LICENSE). The StatsBomb data is not covered by this licence; it remains subject to the StatsBomb Public Data User Agreement.

## Author

Abdullah Mohammed Ibrahim, solo project. [GitHub: Abdullah29batt](https://github.com/Abdullah29batt)
