"""The chances behind penalties and own goals, and a location-only xG estimate.

    python report/chances.py --fit         # refit the location model and 1v1 value (needs report/cache_all.py)
    python report/chances.py 3869685       # list the penalty / own-goal chances of a match
    python report/chances.py --one-v-one   # list the shots behind the 1v1 value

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
  - otherwise the LOCATION ESTIMATE below, at the foul / touch location;
  - for a foul, raised to the 1V1 VALUE if the player was through on goal (below).

LOCATION ESTIMATE
A logistic regression on two features, distance and angle to goal (the same
definitions as src/zontact/features.py), fitted on every open-play, non-header shot
of the 2022 World Cup (target: goal or not). Header/open-play features are left out
because a foul or touch has neither. Coefficients are saved in location_xg.json.
LIMIT: it only knows WHERE the chance was. A player clean through on goal is worth
more than an average shot from the same spot, so on its own the estimate is
conservative for 1v1s. The 360 check below corrects that for fouls.

THROUGH ON GOAL (StatsBomb 360), for penalties won by a foul
THE RULE
  Draw the triangle between the fouled player and the two goalposts, (120, 36)
  and (120, 44). In the 360 frame of the foul, count the opponents inside it,
  leaving out:
    - the goalkeeper (his distance from the fouled player is reported instead);
    - the defender who made the foul: the opponent nearest the fouled player, if
      within FOULER_RADIUS (2) yards. He stands at the triangle's tip, so whether
      he counts as "inside" would come down to rounding. If that nearest opponent
      is the goalkeeper, he made the foul and no outfield player is left out.
  0 defenders  -> a 1v1: the denied chance is raised to the 1v1 value below
                  (max(location estimate, 1v1 value), so it never goes down).
  1 or more    -> the location estimate stays.
  No 360 frame, or part of the triangle outside the camera's view (a defender
  there would be invisible) -> the location estimate stays, and the
  description says why.
  Handballs: no player was fouled, so the check doesn't apply.
WHERE THE 1v1 VALUE COMES FROM
  The same test on real shots: the mean StatsBomb xG of every 2022 World Cup
  open-play, non-header shot from inside the box with no defender in the triangle
  between the shooter and the posts (triangle fully in camera view). It is fitted
  with the location model (--fit) and saved in location_xg.json under "one_v_one",
  with the number of shots and their real conversion rate.
LIMITS
  The triangle is narrow (its base is the 8-yard goal mouth), so it catches "a clear
  line to goal" rather than a true breakaway: defenders a few yards to the side
  don't count. In the 2022 World Cup it was empty for most penalty fouls and for
  most in-box shots. Because the 1v1 value is measured with the same test, the raise
  is consistent: it values the foul as an average in-box shot with a clear line.
  The frame is a broadcast-camera snapshot at the moment of the foul: a defender
  recovering from behind is not "in the triangle" yet, and a 1v1 from a tight
  angle is worth less than the average 1v1 used here.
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

from load_match import SHOOTOUT_PERIOD, has_frames, is_cached, load, load_frames, load_index

MODEL_FILE = Path(__file__).resolve().parent / "location_xg.json"
GOAL_X, GOAL_Y = 120.0, 40.0
POSTS = ((GOAL_X, 36.0), (GOAL_X, 44.0))
# A shot "led to" a handball / own goal if it came at most LOOKBACK events and
# LOOKBACK_SECONDS before it (a save, blocks and the own-goal record can sit in between).
LOOKBACK = 8
LOOKBACK_SECONDS = 5
# The opponent within this many yards of the fouled player is the one who fouled him.
FOULER_RADIUS = 2.0


def _in_box(x: float, y: float) -> bool:
    return x >= 102 and 18 <= y <= 62


# ── Location-only xG ─────────────────────────────────────────────────────────
def _features(x, y) -> np.ndarray:
    """Distance and angle to the goal centre, as in zontact.features (attacking towards x = 120)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    distance = np.sqrt((GOAL_X - x) ** 2 + (GOAL_Y - y) ** 2)
    angle = np.degrees(np.arctan2(np.abs(GOAL_Y - y), GOAL_X - x))
    return np.column_stack([distance, angle])


def _open_play_shots(ev: pd.DataFrame) -> pd.DataFrame:
    return ev[(ev["type"] == "Shot") & (ev["period"] != SHOOTOUT_PERIOD)
              & (ev["shot_type"] == "Open Play") & (ev["shot_body_part"] != "Head")]


def fit_location_model() -> dict:
    """Fit the distance+angle model and the 1v1 value on all cached matches; save both."""
    from sklearn.linear_model import LogisticRegression

    shots = []
    for m in load_index(download=False):
        if is_cached(m["match_id"]):
            _, ev, _ = load(m["match_id"], download=False)
            shots.append(_open_play_shots(ev))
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
    box = one_v_one_shots()
    checked = box[box["in_view"]]
    one = checked[checked["defenders"] == 0]
    params["one_v_one"] = {
        "xg": round(float(one["xg"].mean()), 4),
        "shots": int(len(one)),
        "goals": int(one["goal"].sum()),
        "conversion": round(float(one["goal"].mean()), 4),
        "definition": f"mean StatsBomb xG of the {len(one)} open-play, non-header shots from inside the box "
                      f"with no defender (goalkeeper excluded) in the triangle between the shooter and the "
                      f"posts, out of {len(checked)} in-box shots whose triangle was fully in the 360 camera "
                      f"view ({len(box)} in-box shots in total), 2022 World Cup",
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


def one_v_one_xg() -> float:
    return float(location_params()["one_v_one"]["xg"])


# ── Through on goal: the 360 goal view ───────────────────────────────────────
def _in_triangle(px: np.ndarray, py: np.ndarray, a, b, c) -> np.ndarray:
    """True for points inside triangle abc, edges included: on the same side of all three edges."""
    def side(p1, p2):
        return (px - p2[0]) * (p1[1] - p2[1]) - (p1[0] - p2[0]) * (py - p2[1])
    d = np.array([side(a, b), side(b, c), side(c, a)])
    return ~((d < 0).any(axis=0) & (d > 0).any(axis=0))


@dataclass
class GoalView:
    defenders: int                 # opponents in the triangle (keeper, and fouler if asked, left out)
    keeper_distance: float | None  # yards from the player to the opposing keeper (None: keeper not in view)
    in_view: bool                  # the whole triangle was inside the camera's visible area


def goal_view(frames, event_id: str, x: float, y: float, skip_fouler: bool) -> GoalView | None:
    """What the 360 frame of one event shows between the player at (x, y) and the goal.

    (x, y) is in the attacking direction (towards x = 120). Frames are not always
    stored that way (a Foul Won shares its frame with the Foul Committed, seen from
    the other side), so the frame is turned until the actor (the event's player)
    sits next to (x, y). None: no usable frame for this event.
    """
    if frames is None:
        return None
    players, visible = frames
    f = players[players["event_uuid"] == event_id]
    actor = f[f["actor"]]
    if f.empty or actor.empty:
        return None
    ax, ay = float(actor["x"].iloc[0]), float(actor["y"].iloc[0])
    area = np.asarray(visible.get(event_id, []), float).reshape(-1, 2)
    if math.hypot(ax - x, ay - y) > math.hypot(ax - (120 - x), ay - (80 - y)):
        f = f.assign(x=120 - f["x"], y=80 - f["y"])
        if len(area):
            area = np.column_stack([120 - area[:, 0], 80 - area[:, 1]])
    opp = f[~f["teammate"]]
    keeper, outfield = opp[opp["keeper"]], opp[~opp["keeper"]]
    if skip_fouler and len(opp):
        # The fouler is the nearest opponent, keeper included: if the keeper made the
        # foul, no outfield player is left out.
        near = np.hypot(opp["x"] - x, opp["y"] - y)
        if near.min() <= FOULER_RADIUS and near.idxmin() in outfield.index:
            outfield = outfield.drop(near.idxmin())
    tri = ((x, y), *POSTS)
    inside = int(_in_triangle(outfield["x"].to_numpy(), outfield["y"].to_numpy(), *tri).sum())
    kd = float(math.hypot(keeper["x"].iloc[0] - x, keeper["y"].iloc[0] - y)) if len(keeper) else None
    # In view: the triangle's three corners, each nudged half a yard towards its centre
    # (the posts sit on the goal line, where the visible polygon ends), are all inside
    # the camera's visible area.
    in_view = False
    if len(area) >= 3:
        from matplotlib.path import Path as Polygon
        corners = np.array(tri)
        inward = corners.mean(axis=0) - corners
        corners = corners + 0.5 * inward / np.linalg.norm(inward, axis=1, keepdims=True)
        in_view = bool(Polygon(area).contains_points(corners).all())
    return GoalView(inside, kd, in_view)


@lru_cache(maxsize=8)
def _cached_frames(match_id: int):
    return load_frames(match_id)


def _frames_for(events: pd.DataFrame):
    """The match's 360 frames from the cache (never downloaded here), or None."""
    if "match_id" not in events or events.empty:
        return None
    return _cached_frames(int(events["match_id"].iloc[0]))


def one_v_one_shots() -> pd.DataFrame:
    """Every World Cup open-play, non-header shot from inside the box, with its 360 goal view."""
    rows = []
    for m in load_index(download=False):
        mid = m["match_id"]
        if not (is_cached(mid) and has_frames(mid)):
            continue
        _, ev, labels = load(mid, download=False)
        frames = load_frames(mid)
        for _, sh in _open_play_shots(ev).iterrows():
            x, y = float(sh["location"][0]), float(sh["location"][1])
            if not _in_box(x, y):
                continue
            view = goal_view(frames, sh["id"], x, y, skip_fouler=False)
            rows.append({"match_id": mid, "minute": sh["minute"], "team": sh["team"],
                         "player": labels.get(sh["player"], sh["player"]),
                         "x": x, "y": y, "xg": float(sh["shot_statsbomb_xg"]),
                         "goal": sh["shot_outcome"] == "Goal",
                         "defenders": None if view is None else view.defenders,
                         "in_view": view is not None and view.in_view})
    return pd.DataFrame(rows)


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
    # The 360 check (fouls only); see "THROUGH ON GOAL" above.
    defenders: int | None = None          # defenders between the fouled player and the goal
    keeper_distance: float | None = None  # yards from the fouled player to the keeper
    one_v_one: bool = False               # raised to the 1v1 value
    location_xg: float | None = None      # the location estimate, before any 1v1 raise
    frame_note: str = ""                  # why the 360 check couldn't be used, if it couldn't

    @property
    def added_xg(self) -> float:
        """xG this chance adds on top of non-penalty xG (0 if it's already a counted shot)."""
        return 0.0 if self.already_a_shot else self.xg

    @property
    def distance(self) -> float | None:
        return None if self.x is None else math.hypot(GOAL_X - self.x, GOAL_Y - self.y)

    @property
    def in_box(self) -> bool:
        return self.x is not None and _in_box(self.x, self.y)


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


def _foul_chance(pen: pd.Series, foul: pd.Series, frames, scored: bool) -> Chance:
    """The chance a fouled player had: the location estimate, raised to the 1v1 value
    if the 360 frame shows no defender between him and the goal."""
    x, y = float(foul["location"][0]), float(foul["location"][1])
    loc = location_xg(x, y)
    c = Chance("penalty", pen["team"], pen["minute"], pen["period"], "foul", foul["player"],
               None, x, y, loc, False, scored, location_xg=loc)
    view = goal_view(frames, foul["id"], x, y, skip_fouler=True)
    if frames is None:
        c.frame_note = "no 360 data cached for this match"
    elif view is None:
        c.frame_note = "no 360 frame for this foul"
    else:
        c.defenders, c.keeper_distance = view.defenders, view.keeper_distance
        if not view.in_view:
            c.frame_note = "the 360 camera didn't show the whole way to goal"
        elif view.defenders == 0:
            c.one_v_one = True
            c.xg = max(loc, one_v_one_xg())
    return c


def penalty_chances(events: pd.DataFrame) -> list[Chance]:
    ev = events[events["period"] != SHOOTOUT_PERIOD]
    frames = _frames_for(events)
    flagged = ev[_flag(ev, "foul_won_penalty") | _flag(ev, "foul_committed_penalty")]
    out = []
    for _, pen in ev[(ev["type"] == "Shot") & (ev["shot_type"] == "Penalty")].sort_values("index").iterrows():
        src = flagged[flagged["index"] < pen["index"]].sort_values("index")
        if src.empty:
            continue  # no recorded cause: leave this penalty out rather than guess
        e = src.iloc[-1]
        scored = pen["shot_outcome"] == "Goal"
        if e["type"] == "Foul Won":  # recorded for the attacking team, in its own direction
            out.append(_foul_chance(pen, e, frames, scored))
            continue
        # A handball (Foul Committed by the defending team). Did it block a shot?
        shot = _shot_just_before(ev, e["index"], pen["team"])
        if shot is not None:
            sx, sy = float(shot["location"][0]), float(shot["location"][1])
            out.append(Chance("penalty", pen["team"], pen["minute"], pen["period"], "handball on a shot",
                              shot["player"], e["player"], sx, sy, float(shot["shot_statsbomb_xg"]), True, scored))
        else:
            x, y = _mirror(e["location"])
            loc = location_xg(x, y)
            out.append(Chance("penalty", pen["team"], pen["minute"], pen["period"], "handball", None,
                              e["player"], x, y, loc, False, scored, location_xg=loc))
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
        keeper = f", keeper {c.keeper_distance:.0f} yards away" if c.keeper_distance is not None else ""
        if c.one_v_one:
            value = (f"{c.xg:.2f} xG, the 1v1 value" if c.xg > c.location_xg
                     else f"about {c.xg:.2f} xG from that spot, already above the 1v1 value")
            return (f"won when {name(c.player)} was fouled {where} with no defender between "
                    f"him and the goal{keeper} ({value})")
        if c.frame_note:
            return (f"won when {name(c.player)} was fouled {where} (about {c.xg:.2f} xG from that spot; "
                    f"{c.frame_note}, so location only)")
        cover = f"{c.defenders} defender{'s' if c.defenders != 1 else ''} between him and the goal"
        return f"won when {name(c.player)} was fouled {where} with {cover} (about {c.xg:.2f} xG from that spot)"
    if c.how == "handball on a shot":
        return f"won by a handball from {name(c.opponent)} that blocked a shot by {name(c.player)} ({c.xg:.2f} xG)"
    if c.how == "handball":
        return f"won by a handball from {name(c.opponent)} {where} (about {c.xg:.2f} xG from that spot)"
    if c.how == "shot":
        return f"came from a shot by {name(c.player)} ({c.xg:.2f} xG) that {name(c.opponent)} turned in"
    return f"was turned in by {name(c.opponent)} {where} (about {c.xg:.2f} xG from that spot)"


def main() -> None:
    if "--fit" in sys.argv:
        print(json.dumps(fit_location_model(), indent=2))
        return
    if "--one-v-one" in sys.argv:
        box = one_v_one_shots()
        one = box[box["in_view"] & (box["defenders"] == 0)].sort_values("xg")
        print(one[["match_id", "minute", "team", "player", "x", "y", "xg", "goal"]].round(2).to_string(index=False))
        print(location_params()["one_v_one"])
        return
    from charts import match_clock, match_from_argv

    match, events, labels = load(match_from_argv())
    print(f"Location model: {location_params()['trained_on']}")
    for c in penalty_chances(events) + own_goal_chances(events):
        print(f"  {c.team} {c.kind} {match_clock(c.minute, c.period)}: {describe(c, labels)}"
              f"{' [already a counted shot]' if c.already_a_shot else ''}")
        if c.how == "foul":
            kd = "n/a" if c.keeper_distance is None else f"{c.keeper_distance:.1f}"
            print(f"      360: defenders in triangle {c.defenders}, keeper distance {kd} yards, "
                  f"location estimate {c.location_xg:.3f}, used {c.xg:.3f}"
                  f"{' (1v1)' if c.one_v_one else ''}{' - ' + c.frame_note if c.frame_note else ''}")
    for team in (match["home_team"], match["away_team"]):
        denied, adjusted = chance_adjusted_xg(events, team)
        print(f"  {team}: denied-chance xG {denied:.2f}, chance-adjusted xG {adjusted:.2f}")


if __name__ == "__main__":
    main()
