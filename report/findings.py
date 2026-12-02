"""Auto-generated key findings for any match, written from the numbers.

Each candidate below is a template that is only used when the data supports it
(e.g. "leaned on penalties" needs >= 40% of a team's xG to come from penalties).
The report shows:
  1. always the "result vs chances" finding (from the xG simulation), then
  2. the highest-priority other findings that apply to this match, until there are 3.

No repeated numbers: every finding declares the metrics it quotes (its "keys", e.g.
"npxg:France"). A finding is skipped if an earlier one already quoted one of its
metrics, or if it would show a decimal or percentage that is already on screen;
the next strongest finding is used instead. Some templates offer a second version
without the shared number (e.g. "yet Morocco created the better chances").
No sentence is written for a specific match: all names and numbers come from the data.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import pandas as pd

from chances import describe, own_goal_chances, penalty_chances
from charts import match_clock, red_cards
from load_match import SHOOTOUT_PERIOD, shootout_score
from pressing import shares
from win_probability import Simulation

# A penalty "came from a real chance" if the chance that earned it was worth at least this much xG.
REAL_CHANCE = 0.15
MODE_WORDS = {"non_penalty": "non-penalty", "all": "all (incl. penalties)", "chance_adjusted": "chance-adjusted"}
MODE_KEYS = {"non_penalty": "npxg", "all": "xg", "chance_adjusted": "cadj_xg"}

# Numbers that count as "the same number" if they appear twice: decimals (3.17) and percentages (62%).
NUMBER = re.compile(r"\d+\.\d+|\d+%")


@dataclass
class Finding:
    priority: float
    text: str
    keys: set[str] = field(default_factory=set)  # metrics this text quotes, e.g. {"npxg:France"}

    @property
    def numbers(self) -> set[str]:
        return set(NUMBER.findall(self.text))


def _plural(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def _score(match: dict) -> str:
    return f"{match['home_score']}–{match['away_score']}"


def _get(stats: pd.DataFrame, row: str, team: str) -> float:
    return float(stats.at[row, team])


# ── 1. Result vs chances (always shown) ──────────────────────────────────────
def result_vs_chances(match: dict, events: pd.DataFrame, sim: Simulation, labels: dict) -> Finding:
    home, away = match["home_team"], match["away_team"]
    hs, as_ = match["home_score"], match["away_score"]
    p = sim.probs
    xg = {home: sim.xg[0], away: sim.xg[1]}
    win = {home: p["home"], away: p["away"]}
    n = f"{sim.n_sims:,}"
    pens = MODE_WORDS[sim.mode]
    metric = MODE_KEYS[sim.mode]
    keys = {f"{metric}:{home}", f"{metric}:{away}", "simulation"}

    if hs != as_:
        w, l = (home, away) if hs > as_ else (away, home)
        won = f"{max(hs, as_)}–{min(hs, as_)}"  # winner's score first: "Iran won 2–0", not "0–2"
        if win[w] >= win[l] and win[w] >= 0.5:
            text = (f"**{w} won {won} and the chances back it up:** on {pens} xG "
                    f"({xg[w]:.2f} vs {xg[l]:.2f}) they win {win[w]:.0%} of {n} simulated matches.")
        elif win[w] >= win[l]:
            text = (f"**{w} won {won}, a fair but far from certain result:** xG {xg[w]:.2f} vs "
                    f"{xg[l]:.2f} ({pens}); simulations give {w} {win[w]:.0%}, a draw {p['draw']:.0%} "
                    f"and {l} {win[l]:.0%}.")
        else:
            text = (f"**{w} won {won} against the run of the chances:** {l} created more "
                    f"{pens} xG ({xg[l]:.2f} vs {xg[w]:.2f}) and win {win[l]:.0%} of {n} simulations, "
                    f"{w} only {win[w]:.0%}.")
    else:
        better, worse = (home, away) if win[home] >= win[away] else (away, home)
        if abs(win[home] - win[away]) < 0.15:
            text = (f"**The {_score(match)} draw was fair on chances:** {pens} xG {xg[home]:.2f}–{xg[away]:.2f}; "
                    f"in simulations {home} win {win[home]:.0%}, {away} {win[away]:.0%}, "
                    f"draw {p['draw']:.0%}.")
        else:
            text = (f"**{better} deserved more than a {_score(match)} draw:** {pens} xG {xg[better]:.2f} vs "
                    f"{xg[worse]:.2f}; they win {win[better]:.0%} of {n} simulations, {worse} "
                    f"{win[worse]:.0%}.")

    # Own goals are simulated as the chance they came from: say which.
    for c in own_goal_chances(events):
        who = labels.get(c.opponent, c.opponent)
        if c.how == "shot":
            text += (f" {c.team}'s own goal (by {who}) came from a shot by {labels.get(c.player, c.player)}, "
                     f"so it is simulated as that shot ({c.xg:.2f} xG).")
        else:
            text += (f" {c.team}'s own goal (by {who}, {c.distance:.0f} yards from goal) is simulated as a "
                     f"chance from that spot, about {c.xg:.2f} xG, not as a certain goal.")
    so = shootout_score(events, home, away)
    if so:
        winner = home if so[0] > so[1] else away
        text += f" {winner} then won the penalty shootout {max(so)}–{min(so)}."
    return Finding(1.0, text, keys)


# ── 2. Optional findings: each returns a list of versions (preferred first) ──
def penalty_dependence(match, events, stats, labels) -> list[Finding]:
    """A team whose xG was mostly penalties, with how each penalty was won.

    The headline depends on the chances behind the penalties: if every one came from a
    real chance (>= REAL_CHANCE xG), the penalties were earned by chances, so we don't
    suggest the team "leaned on" penalties.
    """
    chances = penalty_chances(events)
    best = None
    for team in (match["home_team"], match["away_team"]):
        xg, npxg, pens = _get(stats, "xg", team), _get(stats, "npxg (non-penalty)", team), int(stats.at["penalties", team])
        if not (pens and xg > 0 and (xg - npxg) / xg >= 0.4):
            continue
        share = (xg - npxg) / xg
        mine = [c for c in chances if c.team == team]
        how = "; ".join(f"the {match_clock(c.minute, c.period)} penalty was {describe(c, labels)}" for c in mine)
        how = how[0].upper() + how[1:] + "." if how else ""
        title = (f"**{team}'s penalties came from real chances:**" if mine and all(c.xg >= REAL_CHANCE for c in mine)
                 else f"**{team}'s xG leaned on penalties:**")
        n_pens = _plural(pens, 'penalty', 'penalties')
        keys = {f"xg:{team}", f"pen_share:{team}", f"denied:{team}"}
        # Second version (same facts in xG instead of a percentage) for when the share
        # happens to equal a number already shown in another finding.
        versions = [Finding(0.9, f"{title} {n_pens} made up {share:.0%} of their {xg:.2f} xG. {how}".strip(), keys),
                    Finding(0.9, f"{title} {n_pens} made up {xg - npxg:.2f} of their {xg:.2f} xG. {how}".strip(), keys)]
        if best is None or share > best[0]:
            best = (share, versions)
    return best[1] if best else []


def red_card(match, events, labels) -> list[Finding]:
    reds = red_cards(events)
    if reds.empty:
        return []
    r = reds.sort_values("index").iloc[0]
    kind = "second yellow" if (r.get("foul_committed_card") == "Second Yellow"
                               or r.get("bad_behaviour_card") == "Second Yellow") else "red card"
    opp = match["away_team"] if r["team"] == match["home_team"] else match["home_team"]
    text = (f"**{r['team']} went down to ten men** at {match_clock(r['minute'], r['period'])} "
            f"({labels.get(r['player'], r['player'])}, {kind}).")
    # Only compare before/after if there was meaningful time left; a few minutes say nothing.
    ev = events[events["period"] != SHOOTOUT_PERIOD]
    last = ev[ev["period"] == ev["period"].max()]["minute"].max()
    if last - r["minute"] >= 10:
        after = ev[(ev["type"] == "Shot") & (ev["team"] == opp) & (ev["index"] > r["index"])]
        return [Finding(0.95, text + f" {opp} took {_plural(len(after), 'shot', 'shots')} worth "
                                     f"{after['shot_statsbomb_xg'].sum():.2f} xG after the card.",
                        {"red_card", f"xg_after_red:{opp}"}),
                Finding(0.95, text, {"red_card"})]
    return [Finding(0.95, text, {"red_card"})]


def shots_quality(match, stats) -> list[Finding]:
    h, a = match["home_team"], match["away_team"]
    shots = {t: int(stats.at["shots", t]) for t in (h, a)}
    on_target = {t: int(stats.at["shots_on_target", t]) for t in (h, a)}
    npxg = {t: _get(stats, "npxg (non-penalty)", t) for t in (h, a)}
    np_shots = {t: shots[t] - int(stats.at["penalties", t]) for t in (h, a)}
    for t, o in ((h, a), (a, h)):
        if shots[t] == 0:
            return [Finding(0.9, f"**{t} did not manage a single shot**, while {o} had {shots[o]} "
                                 f"({on_target[o]} on target).", {f"shots:{h}", f"shots:{a}", f"sot:{o}"})]
    q = {t: npxg[t] / np_shots[t] if np_shots[t] else 0.0 for t in (h, a)}
    more, fewer = (h, a) if shots[h] >= shots[a] else (a, h)
    if shots[more] >= 1.5 * shots[fewer] and q[fewer] >= 1.3 * q[more]:
        return [Finding(0.8, f"**{more} shot more, {fewer} shot better:** {shots[more]} shots to {shots[fewer]}, "
                             f"but {fewer}'s chances were worth more on average ({q[fewer]:.2f} vs {q[more]:.2f} "
                             f"non-penalty xG per shot).",
                        {f"shots:{h}", f"shots:{a}", f"xg_per_shot:{h}", f"xg_per_shot:{a}"})]
    shot_keys = {f"shots:{h}", f"shots:{a}", f"sot:{h}", f"sot:{a}"}
    if shots[more] >= 1.5 * shots[fewer] and npxg[more] >= 1.5 * max(npxg[fewer], 0.01):
        return [Finding(0.6, f"**{more} dominated the chances:** {shots[more]} shots to {shots[fewer]}, "
                             f"{on_target[more]} on target to {on_target[fewer]}.", shot_keys)]
    # Always-available fallback (low priority): a plain shot count, so every match gets 3 findings.
    return [Finding(0.15, f"**Shots:** {h} {shots[h]} ({on_target[h]} on target), "
                          f"{a} {shots[a]} ({on_target[a]} on target).", shot_keys)]


def possession(match, stats) -> list[Finding]:
    h, a = match["home_team"], match["away_team"]
    pos = {t: _get(stats, "possession_pct (pass share)", t) for t in (h, a)}
    comp = {t: _get(stats, "pass_completion_pct", t) for t in (h, a)}
    npxg = {t: _get(stats, "npxg (non-penalty)", t) for t in (h, a)}
    keys = {f"possession:{h}", f"possession:{a}", f"completion:{h}", f"completion:{a}"}
    # Last resort if the percentages clash with numbers already shown: the pass counts.
    n_pass = {t: int(stats.at["passes_attempted", t]) for t in (h, a)}
    count_keys = {f"passes:{h}", f"passes:{a}"}
    ball, other = (h, a) if pos[h] >= pos[a] else (a, h)
    if pos[ball] - pos[other] < 10:
        return [Finding(0.2, f"**Possession was evenly shared** ({pos[h]:.0f}%–{pos[a]:.0f}% of passes, "
                             f"{comp[h]:.0f}% vs {comp[a]:.0f}% completion).", keys),
                Finding(0.2, f"**Possession was evenly shared:** {h} {n_pass[h]} passes, "
                             f"{a} {n_pass[a]}.", count_keys)]
    text = (f"**{ball} had the ball:** {pos[ball]:.0f}% of the match's passes at {comp[ball]:.0f}% "
            f"completion, against {pos[other]:.0f}% and {comp[other]:.0f}% for {other}")
    counts = f"**{ball} had the ball:** {n_pass[ball]} passes to {n_pass[other]} for {other}"
    if npxg[other] > npxg[ball]:
        # Preferred: quote the xG. If the xG is already on screen, say it without the numbers.
        return [Finding(0.75, text + f", yet {other} created more non-penalty xG "
                                     f"({npxg[other]:.2f} vs {npxg[ball]:.2f}).",
                        keys | {f"npxg:{h}", f"npxg:{a}"}),
                Finding(0.75, text + f", yet {other} created the better chances.", keys),
                Finding(0.75, counts + f", yet {other} created the better chances.", count_keys)]
    return [Finding(0.5, text + ".", keys), Finding(0.5, counts + ".", count_keys)]


def pressing(match, events, stats) -> list[Finding]:
    h, a = match["home_team"], match["away_team"]
    ppda = {t: _get(stats, "ppda", t) for t in (h, a)}
    if any(math.isnan(v) for v in ppda.values()):
        return []
    hard, soft = (h, a) if ppda[h] <= ppda[a] else (a, h)
    if ppda[soft] < 1.3 * ppda[hard]:
        return []
    sh = shares(match, events)
    base = (f"**{hard} pressed harder:** a PPDA of {ppda[hard]:.1f} against {ppda[soft]:.1f}, i.e. fewer "
            f"opponent passes allowed per defensive action in the pressing zone")
    hi, si = sh[hard]["opp_half_pct"], sh[soft]["opp_half_pct"]
    if hi >= si:
        text = base + f", with {hi:.0f}% of their defensive actions in the opponent's half ({si:.0f}% for {soft})."
    else:
        text = base + (f", although {soft}'s fewer actions were slightly higher up the pitch "
                       f"({si:.0f}% vs {hi:.0f}% in the opponent's half).")
    ppda_keys = {f"ppda:{h}", f"ppda:{a}"}
    # Second version without the percentages, in case they clash with numbers already shown.
    return [Finding(0.55, text, ppda_keys | {f"opp_half:{h}", f"opp_half:{a}"}),
            Finding(0.55, base + ".", ppda_keys)]


def late_goals(match, events, labels) -> list[Finding]:
    ev = events[(events["period"] != SHOOTOUT_PERIOD)]
    goals = ev[((ev["type"] == "Shot") & (ev["shot_outcome"] == "Goal")) | (ev["type"] == "Own Goal For")]
    total = len(goals)
    late = goals[goals["minute"] >= 79]  # minute 79 = the 80th minute
    # Worth mentioning when 2+ goals came late, or when every goal of the match did.
    if late.empty or (len(late) < 2 and len(late) != total):
        return []
    when = ", ".join(f"{labels.get(g['player'], 'own goal') if g['type'] == 'Shot' else 'own goal'} "
                     f"{match_clock(g['minute'], g['period'])}" for _, g in late.iterrows())
    share = ({2: "Both"}.get(total, "All") if len(late) == total
             else f"{len(late)} of the {total}")
    # Every goal of the match coming late (2+ goals) is the story of the game: rank it higher.
    priority = 0.85 if len(late) == total and total >= 2 else 0.65
    return [Finding(priority, f"**Late drama:** {share} {'goal' if total == 1 else 'goals'} came from the 80th "
                              f"minute on ({when}).", {"late_goals"})]


# StatsBomb shot outcomes in plain words.
OUTCOME_WORDS = {"Saved": "saved", "Off T": "off target", "Wayward": "wayward", "Blocked": "blocked",
                 "Post": "hit the post", "Saved Off Target": "saved", "Saved To Post": "saved onto the post"}


def biggest_miss(match, events, labels) -> list[Finding]:
    ev = events[events["period"] != SHOOTOUT_PERIOD]
    s = ev[(ev["type"] == "Shot") & (ev["shot_outcome"] != "Goal") & (ev["shot_type"] != "Penalty")]
    if s.empty:
        return []
    b = s.loc[s["shot_statsbomb_xg"].idxmax()]
    if b["shot_statsbomb_xg"] < 0.3:
        return []
    goalless = match["home_score"] == 0 and match["away_score"] == 0
    outcome = OUTCOME_WORDS.get(b["shot_outcome"], str(b["shot_outcome"]).lower())
    return [Finding(0.75 if goalless else 0.45,
                    f"**Biggest missed chance:** {labels.get(b['player'], b['player'])} ({b['team']}) at "
                    f"{match_clock(b['minute'], b['period'])}, a {b['shot_statsbomb_xg']:.2f} xG chance ({outcome}).",
                    {"biggest_miss"})]


def key_findings(match: dict, events: pd.DataFrame, labels: dict, stats: pd.DataFrame,
                 sim: Simulation, n: int = 3) -> list[str]:
    """The `n` key findings for this match, most important first, with no number repeated."""
    candidates = [
        penalty_dependence(match, events, stats, labels),
        red_card(match, events, labels),
        shots_quality(match, stats),
        possession(match, stats),
        pressing(match, events, stats),
        late_goals(match, events, labels),
        biggest_miss(match, events, labels),
    ]
    chosen = [result_vs_chances(match, events, sim, labels)]
    used_keys, used_numbers = set(chosen[0].keys), set(chosen[0].numbers)
    # Strongest templates first; within a template, the preferred version first.
    for versions in sorted((c for c in candidates if c), key=lambda c: -c[0].priority):
        if len(chosen) == n:
            break
        for f in versions:
            if not (f.keys & used_keys) and not (f.numbers & used_numbers):
                chosen.append(f)
                used_keys |= f.keys
                used_numbers |= f.numbers
                break
    # Word joiners around the dash keep "4–2" or "0.46–0.51" on one line when text wraps.
    return [f.text.replace("–", "⁠–⁠") for f in chosen]
