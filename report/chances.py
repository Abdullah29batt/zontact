"""The chances behind penalties and own goals, and a location-only xG estimate.

    python report/chances.py --fit       # refit the location xG model (needs report/cache_all.py)
    python report/chances.py 3869685     # list the penalty / own-goal chances of a match

WHY
Non-penalty xG removes the penalty's ~0.78 xG, but also the chance that EARNED the
penalty: a striker fouled when through on goal had a real chance, which never became
a shot and so has no xG. Likewise an own goal is not a free goal; it comes from an
attacking action (a cross, a shot).

WHAT EACH PENALTY / OWN GOAL IS WORTH
Penalty: the event that earned it is the nearest earlier event flagged as a penalty:
  - a "Foul Won" (the fouled attacker and where it happened), or
  - a "Foul Committed" handball. If the handball blocked a shot (a blocked shot by the
    attacking team just before), the chance is that shot.
Own goal: if a shot by the attacking team led to it (just before), the chance is that
  shot; otherwise it's where the defender touched the ball into his own net.
The chance's value is:
  - the shot's StatsBomb xG if it was a shot. That shot is ALREADY counted in
    non-penalty xG and simulated as a shot, so nothing is added (no double counting);
  - otherwise the LOCATION ESTIMATE below, at the foul / touch location.

LOCATION ESTIMATE
A logistic regression on two features, distance and angle to goal (the same
definitions as src/zontact/features.py), fitted on every open-play, non-header shot
of the 2022 World Cup (target: goal or not). Header/open-play features are left out
because a foul or touch has neither. Coefficients are saved in location_xg.json.
LIMIT: it only knows WHERE the chance was. A player clean through on goal is worth
more than an average shot from the same spot, so the estimate is conservative for
1-v-1s, and it can't tell a clear chance from a crowded one.
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from load_match import SHOOTOUT_PERIOD, is_cached, load, load_index

MODEL_FILE = Path(__file__).resolve().parent / "location_xg.json"
GOAL_X, GOAL_Y = 120.0, 40.0
# A shot "led to" a handball / own goal if it came at most LOOKBACK events and
# LOOKBACK_SECONDS before it (a save, blocks and the own-goal record can sit in between).
LOOKBACK = 8
LOOKBACK_SECONDS = 5


# ── Location-only xG ─────────────────────────────────────────────────────────
def _features(x, y) -> np.ndarray:
    """Distance and angle to the goal centre, as in zontact.features (attacking towards x = 120)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    distance = np.sqrt((GOAL_X - x) ** 2 + (GOAL_Y - y) ** 2)
    angle = np.degrees(np.arctan2(np.abs(GOAL_Y - y), GOAL_X - x))
    return np.column_stack([distance, angle])


def fit_location_model() -> dict:
    """Fit the distance+angle model on all cached World Cup matches and save it."""
    from sklearn.linear_model import LogisticRegression

    shots = []
    for m in load_index(download=False):
        if is_cached(m["match_id"]):
            _, ev, _ = load(m["match_id"], download=False)
            shots.append(ev[(ev["type"] == "Shot") & (ev["period"] != SHOOTOUT_PERIOD)
                            & (ev["shot_type"] == "Open Play") & (ev["shot_body_part"] != "Head")])
    s = pd.concat(shots, ignore_index=True)
    X = _features(s["location"].map(lambda l: l[0]), s["location"].map(lambda l: l[1]))
    y = (s["shot_outcome"] == "Goal").astype(int).to_numpy()
    model = LogisticRegression().fit(X, y)
    params = {
        "features": ["distance", "angle"],
        "coef": [round(float(c), 6) for c in model.coef_[0]],
        "intercept": round(float(model.intercept_[0]), 6),
        "trained_on": f"{len(s)} open-play, non-header shots ({int(y.sum())} goals) "
                      f"from {len(shots)} matches of the 2022 World Cup",
    }
    MODEL_FILE.write_text(json.dumps(params, indent=2) + "\n", encoding="utf-8")
    location_params.cache_clear()
    return params


@lru_cache(maxsize=1)
def location_params() -> dict:
    return json.loads(MODEL_FILE.read_text(encoding="utf-8"))


def location_xg(x: float, y: float) -> float:
    """Estimated xG of a shot from (x, y), attacking towards x = 120."""
    p = location_params()
    z = p["intercept"] + float(np.dot(p["coef"], _features([x], [y])[0]))
    return 1 / (1 + math.exp(-z))


# ── Chances behind penalties and own goals ───────────────────────────────────
@dataclass
class Chance:
    kind: str             # "penalty" or "own goal"
    team: str             # the attacking team (that got the penalty / benefited from the own goal)
    minute: int
    period: int
    how: str              # "foul", "handball", "handball on a shot", "shot", "touch"
    player: str | None    # fouled attacker / shooter
    opponent: str | None  # player who fouled / handled / scored the own goal
    x: float | None       # location in the attacking team's direction
    y: float | None
    xg: float             # value of the chance
    already_a_shot: bool  # the chance is a shot already counted in non-penalty xG
    scored: bool          # the penalty was scored (always True for own goals)

    @property
    def added_xg(self) -> float:
        """xG this chance adds on top of non-penalty xG (0 if it's already a counted shot)."""
        return 0.0 if self.already_a_shot else self.xg

    @property
    def distance(self) -> float | None:
        return None if self.x is None else math.hypot(GOAL_X - self.x, GOAL_Y - self.y)

    @property
    def in_box(self) -> bool:
        return self.x is not None and self.x >= 102 and 18 <= self.y <= 62


def _flag(ev: pd.DataFrame, col: str) -> pd.Series:
    return ev[col].eq(True) if col in ev else pd.Series(False, index=ev.index)


def _shot_just_before(ev: pd.DataFrame, before_index: int, team: str) -> pd.Series | None:
    """A shot by `team` within LOOKBACK events and LOOKBACK_SECONDS before `before_index`, if any."""
    clock = ev["minute"] * 60 + ev["second"]
    ref = ev.loc[ev["index"] == before_index]
    t_ref = float((ref["minute"] * 60 + ref["second"]).iloc[0]) if len(ref) else float("inf")
    recent = ev[(ev["index"] < before_index)].sort_values("index").tail(LOOKBACK)
    shots = recent[(recent["type"] == "Shot") & (recent["team"] == team)
                   & (t_ref - clock.loc[recent.index] <= LOOKBACK_SECONDS)]
    return shots.iloc[-1] if len(shots) else None


def _mirror(loc) -> tuple[float, float]:
    """A defending team's location, seen in the attacking team's direction."""
    return 120 - float(loc[0]), 80 - float(loc[1])


def penalty_chances(events: pd.DataFrame) -> list[Chance]:
    ev = events[events["period"] != SHOOTOUT_PERIOD]
    flagged = ev[_flag(ev, "foul_won_penalty") | _flag(ev, "foul_committed_penalty")]
    out = []
    for _, pen in ev[(ev["type"] == "Shot") & (ev["shot_type"] == "Penalty")].sort_values("index").iterrows():
        src = flagged[flagged["index"] < pen["index"]].sort_values("index")
        if src.empty:
            continue  # no recorded cause: leave this penalty out rather than guess
        e = src.iloc[-1]
        scored = pen["shot_outcome"] == "Goal"
        if e["type"] == "Foul Won":  # recorded for the attacking team, in its own direction
            x, y = float(e["location"][0]), float(e["location"][1])
            out.append(Chance("penalty", pen["team"], pen["minute"], pen["period"], "foul", e["player"],
                              None, x, y, location_xg(x, y), False, scored))
            continue
        # A handball (Foul Committed by the defending team). Did it block a shot?
        shot = _shot_just_before(ev, e["index"], pen["team"])
        if shot is not None:
            sx, sy = float(shot["location"][0]), float(shot["location"][1])
            out.append(Chance("penalty", pen["team"], pen["minute"], pen["period"], "handball on a shot",
                              shot["player"], e["player"], sx, sy, float(shot["shot_statsbomb_xg"]), True, scored))
        else:
            x, y = _mirror(e["location"])
            out.append(Chance("penalty", pen["team"], pen["minute"], pen["period"], "handball", None,
                              e["player"], x, y, location_xg(x, y), False, scored))
    return out


def own_goal_chances(events: pd.DataFrame) -> list[Chance]:
    ev = events[events["period"] != SHOOTOUT_PERIOD]
    out = []
    for _, og in ev[ev["type"] == "Own Goal Against"].sort_values("index").iterrows():
        team = ev.loc[ev["team"] != og["team"], "team"].iloc[0]  # the team that benefited
        shot = _shot_just_before(ev, og["index"], team)
        if shot is not None:
            sx, sy = float(shot["location"][0]), float(shot["location"][1])
            out.append(Chance("own goal", team, og["minute"], og["period"], "shot", shot["player"], og["player"],
                              sx, sy, float(shot["shot_statsbomb_xg"]), True, True))
            continue
        # No shot: use where the defender last touched the ball (the own-goal event itself
        # is placed where the ball crossed the line, which would make every own goal ~1 xG).
        touches = ev[(ev["index"] < og["index"]) & (ev["player"] == og["player"])
                     & ev["location"].notna()].sort_values("index")
        loc = touches.iloc[-1]["location"] if len(touches) else og["location"]
        x, y = _mirror(loc)
        out.append(Chance("own goal", team, og["minute"], og["period"], "touch", None, og["player"],
                          x, y, location_xg(x, y), False, True))
    return out


def chance_adjusted_xg(events: pd.DataFrame, team: str) -> tuple[float, float]:
    """(denied-chance xG from penalties, chance-adjusted xG) for one team.

    chance-adjusted xG = non-penalty xG + the xG of the chances that earned penalties
    (chances that were already a counted shot add nothing).
    """
    ev = events[events["period"] != SHOOTOUT_PERIOD]
    shots = ev[(ev["type"] == "Shot") & (ev["team"] == team) & (ev["shot_type"] != "Penalty")]
    denied = sum(c.added_xg for c in penalty_chances(events) if c.team == team)
    return denied, float(shots["shot_statsbomb_xg"].sum()) + denied


def describe(c: Chance, labels: dict) -> str:
    """Plain-English description of how a penalty or own goal came about."""
    name = lambda p: labels.get(p, p) if p else ""  # noqa: E731
    where = (f"in the box, {c.distance:.0f} yards from goal" if c.in_box
             else f"{c.distance:.0f} yards from goal") if c.x is not None else ""
    if c.how == "foul":
        return f"won when {name(c.player)} was fouled {where} (about {c.xg:.2f} xG from that spot)"
    if c.how == "handball on a shot":
        return f"won by a handball from {name(c.opponent)} that blocked a shot by {name(c.player)} ({c.xg:.2f} xG)"
    if c.how == "handball":
        return f"won by a handball from {name(c.opponent)} {where} (about {c.xg:.2f} xG from that spot)"
    if c.how == "shot":
        return f"came from a shot by {name(c.player)} ({c.xg:.2f} xG) that {name(c.opponent)} turned in"
    return f"was turned in by {name(c.opponent)} {where} (about {c.xg:.2f} xG from that spot)"


def main() -> None:
    if "--fit" in sys.argv:
        print(fit_location_model())
        return
    from charts import match_clock, match_from_argv

    match, events, labels = load(match_from_argv())
    print(f"Location model: {location_params()['trained_on']}")
    for c in penalty_chances(events) + own_goal_chances(events):
        print(f"  {c.team} {c.kind} {match_clock(c.minute, c.period)}: {describe(c, labels)}"
              f"{' [already a counted shot]' if c.already_a_shot else ''}")
    for team in (match["home_team"], match["away_team"]):
        denied, adjusted = chance_adjusted_xg(events, team)
        print(f"  {team}: denied-chance xG {denied:.2f}, chance-adjusted xG {adjusted:.2f}")


if __name__ == "__main__":
    main()
