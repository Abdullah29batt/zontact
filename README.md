# ZONTACT

**Football analytics for clubs that don't have an analytics department yet.**

Most Egyptian and MENA clubs make recruitment and match decisions with little or no data
analysis. Event data, expected-goals models and tactical visualisations are standard in
Europe's top leagues but rare in the region. ZONTACT is my solo project to build that toolkit
step by step, starting with the core building blocks on public data:

- an **expected-goals (xG) model** trained on StatsBomb event data and evaluated against StatsBomb's own xG,
- **shot maps** and **pass networks** generated from match events,
- a **match report** for any 2022 World Cup match (shown below for the final): team stats with PPDA, shot map, xG flow, pass networks, defensive heatmaps, an xG-based win-probability simulation and auto-generated key findings,
- an **interactive Streamlit app** that shows the report for all 64 matches and runs fully offline,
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

A match report built from StatsBomb event data (match 3869685) by the scripts in [`report/`](report/).
Every calculation is a function of the match id, so the same report works for all 64 matches of the tournament (see the [app](#interactive-app)).
Every number below is printed by those scripts. All stats cover periods 1–4 (90 minutes plus extra time) and exclude the penalty shootout, which Argentina won 4–2.

| | Argentina | France |
|---|---|---|
| Goals | 3 | 3 |
| Shots (on target) | 20 (10) | 10 (5) |
| xG / non-penalty xG | 2.76 / 1.97 | 2.27 / 0.71 |
| Chance-adjusted xG (non-penalty xG + chances that earned penalties) | 2.14 | 0.88 |
| Possession (pass share / time) | 54.9% / 54.6% | 45.1% / 45.4% |
| Passes, completion | 693, 80.8% | 570, 76.1% |
| Completed passes, kick-off to 41' (same window) | 233 (5.75 / min) | 116 (2.86 / min) |
| PPDA (lower = more pressing) | 9.77 | 12.03 |
| Defensive actions in the opponent's half | 38% of 90 | 41% of 73 |
| **Simulated result, chance-adjusted xG** (100,000 runs) | **69% win** | **12% win** (draw 19%) |
| Simulated result, non-penalty xG | 70% win | 10% win (draw 20%) |
| Simulated result, all xG incl. penalties | 49% win | 27% win (draw 24%) |

**Key findings:**
- **France didn't shoot for 67 minutes.** Their first shot came in the 68th minute, and before Mbappé's 80th-minute penalty they had 0.15 xG. Two penalties make up 69% of France's xG.
- **On open-play chances Argentina were the clearly better team.** In the chance-adjusted simulation they win 69% of matches and France 12%. Counting each penalty at 0.78 xG narrows that to 49% vs 27%, and the real 3–3 comes up in 8% of runs.
- **What the 360 data shows about the penalties.** In the StatsBomb 360 frame of Kolo Muani's foul (80'), no defender stood in the triangle between him and the goalposts (Otamendi, who fouled him, is left out) and the goalkeeper was 17 yards away. So the denied chance is valued at the 1v1 value, 0.17 xG, instead of the 0.04 a shot from that spot is worth by location alone (21 yards from the centre of goal, at a tight angle). Di María's foul for Argentina's 23' penalty passes the same test, so both teams get 0.17 denied-chance xG. The 118' penalty was a Montiel handball blocking an Mbappé shot worth 0.03 xG, which is already counted. (Caveat: the triangle is narrow, so it detects a clear line to goal rather than a true breakaway; Di María had defenders close by, just outside it.)
- **Argentina had twice France's passing rate before France's first change.** From kick-off to Deschamps' double substitution at 41' (Dembélé and Giroud off, 40.5 minutes of play), Argentina completed 233 passes to France's 116: 5.75 vs 2.86 per minute. Over each team's own window up to its first substitution (in this match also each team's longest spell with an unchanged eleven), the rates are 4.44 per minute for Argentina (until 64', 71.4 minutes of play including first-half stoppage time) and 2.86 for France.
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
- **Pass networks:** completed passes only, in each team's longest spell with an unchanged eleven (every substitution or red card starts a new spell). The window is shown in the chart title, and spells under 30 minutes are flagged as a small sample. Using only the time before the first change can mislead: France v Australia had an injury substitution after 12 minutes, but France's longest unchanged spell ran 13'–77'.
- **Simulation:** treats each chance as an independent coin flip weighted by its xG. That ignores rebounds, game state and finishing skill (see the comments in [`report/win_probability.py`](report/win_probability.py)).
- **Penalties, three ways.** *Non-penalty* xG removes each penalty but also the chance that earned it. *All shots* counts each penalty at ~0.78 xG. **Chance-adjusted** (the default) replaces each penalty with the chance that earned it:
  - a foul is valued as a shot from where it happened, raised to the **1v1 value** when the player had a clear line to goal (360 check below);
  - a handball that blocked a shot is that shot, which is already counted, so nothing is added twice.
- **Own goals** are simulated as the chance they came from: the shot that led to them (already counted), or an estimated shot from where the defender turned the ball in. They are not added as certain goals.
- **Location xG estimate** ([`report/chances.py`](report/chances.py)): a logistic regression on distance and angle to goal (the same features as `src/zontact/features.py`), fitted on all 1,130 open-play, non-header shots of the 2022 World Cup. Its coefficients are in [`report/location_xg.json`](report/location_xg.json); refit with `python report/chances.py --fit`.
  - **How well it does:** it correlates 0.80 with StatsBomb's xG for the same shots, with an AUC of 0.800 against StatsBomb's 0.839.
  - **Limit:** it only knows the location, so a player clean through on goal is worth more than its estimate. The 360 check corrects this for fouls.
- **Through on goal (StatsBomb 360)**, for penalties won by a foul:
  - **Rule:** draw the triangle between the fouled player and the two goalposts, and count the opponents inside it in the 360 frame of the foul. The goalkeeper is left out (his distance is reported instead), and so is the defender who made the foul (the nearest opponent within 2 yards, unless that is the keeper).
  - **0 defenders = 1v1:** the denied chance is raised to the 1v1 value. With 1 or more, the location estimate stays.
  - **1v1 value, 0.17 xG:** the mean StatsBomb xG of the 395 open-play, non-header World Cup shots from inside the box that pass the same test (80 of them scored, 20%). It is computed by `python report/chances.py --fit` and stored in [`report/location_xg.json`](report/location_xg.json); `--one-v-one` lists the shots.
  - **Fallback:** with no 360 frame, or part of the triangle outside the camera's view, the location estimate stays and the description says why (e.g. Ecuador v Senegal).
  - **Limits:** the triangle's base is the 8-yard goal mouth, so it is narrow. It detects a clear line to goal, not a breakaway: every penalty foul with a usable frame in 2022 passed it. A 1v1 from a tight angle is still valued as an average one.

### Interactive app

[`app.py`](app.py) is a Streamlit app showing this report for **any of the 64 matches** of the 2022 World Cup:
- **Sidebar:** pick a match, grouped by stage.
- **Header:** score, shootout, stage, date and stadium.
- **Five tabs:** Overview (KPI cards and three auto-generated key findings), Shots, Passing, Pressing, and Win probability (chance-adjusted by default, with "without penalties" and "with penalties" options, plus a 10,000–100,000 simulation slider).

```bash
python report/cache_all.py   # once, with internet: all 64 matches + 360 frames (~95 MB) into report/data/
streamlit run app.py         # then works fully offline
```

How it works:
- **Offline:** the app never downloads. It reads only `report/data/`, and a match missing from the cache shows a message telling you to run `cache_all.py`. The 360 frames are read from the cache too; without them the penalty values fall back to the location estimate, with a note.
- **Team colours:** each team has a kit colour, adjusted per match so it is readable on the dark background (contrast ≥ 3.5:1) and clearly different from the opponent's, with a fallback pair if needed. See [`report/colors.py`](report/colors.py).
- **Key findings:** written from templates driven by the match's numbers (result vs xG, penalties, red cards, shot volume vs quality, possession, pressing, late goals, biggest miss). Each template is used only when the data supports it, and no number appears in two findings: a finding that would repeat a metric or a number already shown is replaced by the next strongest one. See [`report/findings.py`](report/findings.py).
- **Labels never overlap:** goal and player labels are placed by measuring their rendered size and taking the first free spot. When a team scored more than 3 goals close together, its goals are numbered on the pitch and listed in a key beside it. Checked on all 64 matches: no overlapping labels.
- **Speed:** only the open tab is drawn, and every result is cached. In testing, a match opened for the first time loaded in about 1–1.7 s per tab, and a revisited tab in about 0.6 s.

Deep links such as `?match=3869486&tab=Passing` open a specific match and tab.

---

## Architecture

```mermaid
flowchart LR
    subgraph done["Done"]
        A[StatsBomb Open Data<br/>events JSON] --> B[Loading, cleaning<br/>& feature engineering]
        B --> C[xG model<br/>logistic regression]
        B --> D[Visualisations<br/>shot map, pass network]
        C --> E[xG map +<br/>evaluation report]
        B --> M[Match report<br/>any 2022 WC match]
        M --> S[Streamlit app<br/>offline, 64 matches]
    end
    subgraph planned["Planned (not built yet)"]
        F[Reports for other<br/>competitions + PDF export]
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
- [x] Match report for any 2022 World Cup match (`report/`): team stats incl. PPDA, shot map, xG flow, pass networks, defensive heatmaps, Monte Carlo win probability, auto-generated key findings
- [x] Streamlit app (`app.py`) for all 64 matches, with an offline cache (`report/cache_all.py`)

### Planned
None of these exist in the repo yet.
- [ ] **Match report beyond the 2022 World Cup:** other StatsBomb competitions, and export as a single multi-panel PDF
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
| App | Streamlit (cached data, lazy tabs, offline cache) |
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
├── app.py                    # Streamlit app: the match report for all 64 matches
├── .streamlit/config.toml    # app theme (dark, #0A1628)
├── report/                   # match report: every function takes a match id
│   ├── load_match.py         #   cache layout, load(match_id), player labels, overview
│   ├── cache_all.py          #   download all 64 matches to report/data/ (git-ignored)
│   ├── colors.py             #   readable, distinct team colours per match
│   ├── chances.py            #   chances behind penalties and own goals, location xG, 360 1v1 check
│   ├── location_xg.json      #   distance/angle model + 1v1 value (python report/chances.py --fit)
│   ├── team_stats.py         #   possession, shots, xG, passing, PPDA -> output/team_stats.csv
│   ├── charts.py             #   shot map + xG flow (and the shared dark theme)
│   ├── pass_networks.py      #   pass networks for each team's longest unchanged eleven
│   ├── pressing.py           #   defensive-action heatmaps
│   ├── win_probability.py    #   Monte Carlo on xG
│   ├── findings.py           #   auto-generated key findings
│   └── output/               #   the final's CSV + PNG charts (200 dpi; 150 dpi copies in docs/images/report/)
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

# Match report scripts: the final by default, or pass any match id (e.g. 3869486)
python report/load_match.py
python report/team_stats.py
python report/charts.py
python report/pass_networks.py
python report/pressing.py
python report/win_probability.py

# Interactive app (download all 64 matches once, then it runs offline)
python report/cache_all.py
streamlit run app.py
```

With `make` installed: `make all`, or `make xg`, `make figures`, `make test`, `make cache`, `make app`.

## Limitations
- Small sample: 490 shots from 20 matches of one season. The held-out test set has only 16 goals.
- Four features only. There is no information on defenders, goalkeeper position or assist type (StatsBomb freeze frames are not used yet).
- Penalties and free kicks are pooled with open-play shots and separated only by the `is_open_play` flag.
- The data comes from La Liga, the Champions League and the 2022 World Cup, not yet from Egyptian/MENA competitions.
- The match report and app cover the 2022 World Cup (64 matches). Other competitions are planned.
- The key findings are template-based: they can only describe patterns the templates check for, and their thresholds (e.g. "10+ points of possession difference") are judgement calls.

## Data & attribution

<a href="https://statsbomb.com"><img src="docs/images/statsbomb_logo.png" alt="StatsBomb" width="220"></a>

All match data comes from **[StatsBomb Open Data](https://github.com/statsbomb/open-data)** and is used under the
StatsBomb Public Data User Agreement, which requires any published analysis to credit StatsBomb with its logo.
Raw data is not redistributed in this repository. Download it with `data/download_data.py`.

## Licence

Code: [MIT](LICENSE). The StatsBomb data is not covered by this licence; it remains subject to the StatsBomb Public Data User Agreement.

## Author

Abdullah Mohammed Ibrahim, solo project. [GitHub: Abdullah29batt](https://github.com/Abdullah29batt)
