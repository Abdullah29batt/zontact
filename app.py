"""ZONTACT match report: Streamlit app for all 64 matches of the 2022 World Cup.

    python report/cache_all.py   # once, on good wifi (the app itself never downloads)
    streamlit run app.py

Deep links: ?match=<match_id>&tab=Shots opens a match on a given tab.

Speed: only the open tab is drawn (st.tabs with on_change="rerun"), and every
result is cached, so switching back to a match or tab is instant.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "report"))  # the report modules import each other by name

import streamlit as st  # noqa: E402

from chances import describe, own_goal_chances, penalty_chances  # noqa: E402
from charts import match_clock, shot_map, to_png, xg_flow  # noqa: E402
from colors import match_colors  # noqa: E402
from findings import key_findings  # noqa: E402
from load_match import (STAGE_ORDER, MatchNotCached, is_cached, load,  # noqa: E402
                        load_index, shootout_score)
from pass_networks import pass_networks  # noqa: E402
from pressing import pressing  # noqa: E402
from pressing import shares as defensive_shares  # noqa: E402
from team_stats import team_stats  # noqa: E402
from win_probability import scoreline_figure, simulate  # noqa: E402

TABS = ["Overview", "Shots", "Passing", "Pressing", "Win probability"]
MUTED = "#8A9BB8"
CARD_BG = "#12223D"

st.set_page_config(page_title="ZONTACT · Match report", page_icon="⚽", layout="wide")
st.markdown(f"""
<style>
.block-container {{padding-top: 2rem;}}
[data-testid="stSidebar"] {{min-width: 380px; max-width: 380px;}}
.kpi {{background:{CARD_BG}; border:1px solid #1E3355; border-radius:12px; padding:14px 18px; min-height:148px;}}
.kpi .label {{color:{MUTED}; font-size:.78rem; text-transform:uppercase; letter-spacing:.06em;}}
.kpi .vals {{display:flex; justify-content:space-between; align-items:baseline; margin-top:6px;
             font-size:1.75rem; font-weight:700; font-variant-numeric:tabular-nums;}}
.kpi .vals small {{font-size:1rem; font-weight:500; opacity:.8;}}
.kpi .bar {{display:flex; height:6px; border-radius:3px; overflow:hidden; margin-top:10px; background:#1E3355;}}
.kpi .note {{color:{MUTED}; font-size:.75rem; margin-top:8px;}}
.hdr {{display:flex; align-items:center; justify-content:center; gap:28px; margin:.2rem 0 .1rem;}}
.hdr .team {{font-size:2.1rem; font-weight:700;}}
.hdr .score {{font-size:2.6rem; font-weight:800; color:white; font-variant-numeric:tabular-nums;}}
.sub {{text-align:center; color:{MUTED}; font-size:.95rem;}}
.pens {{text-align:center; color:white; font-size:1rem; margin-top:.2rem;}}
</style>""", unsafe_allow_html=True)


# ── Cached data access ───────────────────────────────────────────────────────
@st.cache_data(ttl=60, show_spinner=False)
def get_index() -> list[dict] | None:
    """The match list from the cache, or None if report/cache_all.py was never run."""
    try:
        return load_index(download=False)
    except MatchNotCached:
        return None


@st.cache_resource(max_entries=16, show_spinner=False)
def get_match(match_id: int):
    """(match, events, labels) from the local cache only. Shared, never modified."""
    return load(match_id, download=False)


@st.cache_data(show_spinner=False)
def get_overview(match_id: int) -> dict:
    match, events, labels = get_match(match_id)
    stats = team_stats(match, events)
    sim = simulate(match, events)  # default: chance-adjusted
    return {"stats": stats, "findings": key_findings(match, events, labels, stats, sim),
            "defending": defensive_shares(match, events)}


CHARTS = {
    "shot_map": lambda m, e, l, c: shot_map(m, e, l, c),
    "xg_flow": lambda m, e, l, c: xg_flow(m, e, l, c),
    "pass_networks": lambda m, e, l, c: pass_networks(m, e, l, c),
    "pressing": lambda m, e, l, c: pressing(m, e, c),
}


@st.cache_data(show_spinner=False)
def get_chart(match_id: int, name: str) -> bytes:
    match, events, labels = get_match(match_id)
    return to_png(CHARTS[name](match, events, labels, team_colors(match)))


@st.cache_data(show_spinner=False)
def get_simulation(match_id: int, mode: str, n_sims: int) -> dict:
    match, events, labels = get_match(match_id)
    sim = simulate(match, events, mode, n_sims)
    png = to_png(scoreline_figure(match, [sim], team_colors(match), compact=True), dpi=130)
    # How each penalty / own goal was valued, for the explanation under the chart.
    notes = [f"{c.team}, {c.kind} {match_clock(c.minute, c.period)}: {describe(c, labels)}"
             + (" (already counted as a shot)" if c.already_a_shot else "")
             for c in penalty_chances(events) + own_goal_chances(events)]
    return {"probs": sim.probs, "real": sim.real, "p_real": sim.p_real, "xg": sim.xg,
            "shots": sim.shots, "own_goal_xg": sim.own_goal_xg, "png": png, "notes": notes}


def team_colors(match: dict) -> dict[str, str]:
    return match_colors(match["home_team"], match["away_team"])


# ── Sidebar: match selector ──────────────────────────────────────────────────
index = get_index()
if index is None:
    st.error("No offline data found. Run `python report/cache_all.py` once (with internet) "
             "to download all 64 matches, then reload this page.")
    st.stop()


def option_label(m: dict) -> str:
    label = f"{m['stage']} — {m['home_team']} {m['home_score']}-{m['away_score']} {m['away_team']}"
    if m.get("shootout"):
        label += f" ({m['shootout'][0]}-{m['shootout'][1]} pens)"
    if not is_cached(m["match_id"]):
        label += "  · not cached"
    return label


# Grouped by stage (group stage first, final last), then by date within a stage.
ordered = sorted(index, key=lambda m: (STAGE_ORDER.index(m["stage"]) if m["stage"] in STAGE_ORDER else 99,
                                       m["match_date"], m["kick_off"]))
ids = [m["match_id"] for m in ordered]
by_id = {m["match_id"]: m for m in ordered}

params = st.query_params
try:
    default_id = int(params.get("match", ""))
except ValueError:
    default_id = None
if default_id not in by_id:
    default_id = next(m["match_id"] for m in ordered if m["stage"] == "Final")

with st.sidebar:
    st.markdown("## ZONTACT")
    st.caption("Match report · 2022 FIFA World Cup")
    match_id = st.selectbox("Match", ids, index=ids.index(default_id),
                            format_func=lambda i: option_label(by_id[i]))
    st.query_params["match"] = str(match_id)  # keep the URL shareable
    n_cached = sum(is_cached(i) for i in ids)
    st.caption(f"Offline cache: {n_cached}/{len(ids)} matches")
    st.divider()
    logo = ROOT / "docs" / "images" / "statsbomb_logo.png"
    if logo.exists():
        st.image(str(logo), width=160)
    st.caption("Data: StatsBomb Open Data. All stats cover 90 minutes plus extra time; "
               "the penalty shootout is excluded.")

# ── Not cached: clear message, no download ───────────────────────────────────
info = by_id[match_id]
if not is_cached(match_id):
    st.warning(f"**{info['home_team']} v {info['away_team']}** ({info['stage']}) is not in the offline cache, "
               "so it can't be shown without internet.\n\n"
               "To add it, run `python report/cache_all.py` on a working connection; it only downloads "
               "the matches that are missing.")
    st.stop()

match, events, labels = get_match(match_id)
colors = team_colors(match)
home, away = match["home_team"], match["away_team"]

# ── Header ───────────────────────────────────────────────────────────────────
so = shootout_score(events, home, away)
st.markdown(
    f"<div class='hdr'><span class='team' style='color:{colors[home]}'>{home}</span>"
    f"<span class='score'>{match['home_score']} – {match['away_score']}</span>"
    f"<span class='team' style='color:{colors[away]}'>{away}</span></div>"
    + (f"<div class='pens'>{home if so[0] > so[1] else away} win {max(so)}–{min(so)} on penalties</div>"
       if so else "")
    + f"<div class='sub'>{match['stage']} · {match['match_date']} · {match['kick_off']} · "
      f"{match.get('stadium', '')}</div>",
    unsafe_allow_html=True)

requested_tab = params.get("tab")
tabs = st.tabs(TABS, key="tab", on_change="rerun",
               default=requested_tab if requested_tab in TABS else None)


# ── Overview ─────────────────────────────────────────────────────────────────
def kpi(label: str, h: str, a: str, h_num: float | None = None, a_num: float | None = None,
        note: str = "") -> str:
    """One KPI card: home value left, away value right, optional share bar."""
    bar = ""
    if h_num is not None and a_num is not None and h_num + a_num > 0:
        share = h_num / (h_num + a_num) * 100
        bar = (f"<div class='bar'><div style='width:{share:.1f}%;background:{colors[home]}'></div>"
               f"<div style='width:{100 - share:.1f}%;background:{colors[away]}'></div></div>")
    note_html = f"<div class='note'>{note}</div>" if note else ""
    return (f"<div class='kpi'><div class='label'>{label}</div><div class='vals'>"
            f"<span style='color:{colors[home]}'>{h}</span><span style='color:{colors[away]}'>{a}</span>"
            f"</div>{bar}{note_html}</div>")


with tabs[0]:
    if tabs[0].open:
        ov = get_overview(match_id)
        s = ov["stats"]

        def v(row, team):
            return s.at[row, team]

        def ppda(team):
            x = float(v("ppda", team))
            return "–" if x != x else f"{x:.1f}"  # NaN when a team had no defensive actions in the zone

        cards = [
            kpi("Goals", str(match["home_score"]), str(match["away_score"]),
                note=f"Shootout {so[0]}–{so[1]}" if so else ""),
            kpi("Shots (on target)", f"{v('shots', home)} <small>({v('shots_on_target', home)})</small>",
                f"{v('shots', away)} <small>({v('shots_on_target', away)})</small>",
                v("shots", home), v("shots", away)),
            kpi("xG", f"{v('xg', home):.2f}", f"{v('xg', away):.2f}", v("xg", home), v("xg", away),
                note="StatsBomb expected goals, incl. penalties"),
            kpi("Chance-adjusted xG", f"{v('chance-adjusted xg', home):.2f}", f"{v('chance-adjusted xg', away):.2f}",
                v("chance-adjusted xg", home), v("chance-adjusted xg", away),
                note=f"Non-penalty xG {v('npxg (non-penalty)', home):.2f} – {v('npxg (non-penalty)', away):.2f}, "
                     f"plus the chances that earned penalties ({v('penalties', home)} – {v('penalties', away)})"),
            kpi("Possession", f"{v('possession_pct (pass share)', home):.0f}%",
                f"{v('possession_pct (pass share)', away):.0f}%",
                v("possession_pct (pass share)", home), v("possession_pct (pass share)", away),
                note="Share of passes (by time: "
                     f"{v('possession_pct (time, for comparison)', home):.0f}% – "
                     f"{v('possession_pct (time, for comparison)', away):.0f}%)"),
            kpi("Pass completion", f"{v('pass_completion_pct', home):.0f}%", f"{v('pass_completion_pct', away):.0f}%",
                note=f"Passes: {v('passes_attempted', home)} – {v('passes_attempted', away)}"),
            kpi("PPDA", ppda(home), ppda(away),
                note="Opponent passes per defensive action. Lower = more pressing"),
            kpi("Defending high", f"{ov['defending'][home]['opp_half_pct']:.0f}%",
                f"{ov['defending'][away]['opp_half_pct']:.0f}%",
                note=f"Share of defensive actions in the opponent's half "
                     f"(of {ov['defending'][home]['actions']} – {ov['defending'][away]['actions']})"),
        ]
        for row in (cards[:4], cards[4:]):
            cols = st.columns(4)
            for col, card in zip(cols, row):
                col.markdown(card, unsafe_allow_html=True)
            st.write("")

        st.subheader("Key findings")
        st.markdown("\n".join(f"{i}. {f}" for i, f in enumerate(ov["findings"], 1)))
        st.caption("Findings are generated from this match's numbers. The first compares the result "
                   "with a 100,000-run simulation of the chance-adjusted xG (non-penalty shots plus the "
                   "chances that earned penalties).")

# ── Shots ────────────────────────────────────────────────────────────────────
with tabs[1]:
    if tabs[1].open:
        st.image(get_chart(match_id, "shot_map"), width="stretch")
        st.caption("Each marker is a shot; size = xG, stars = goals. Penalty shootout excluded.")
        st.image(get_chart(match_id, "xg_flow"), width="stretch")
        st.caption("Cumulative xG over the match: each step is one shot. Dots = goals.")

# ── Passing ──────────────────────────────────────────────────────────────────
with tabs[2]:
    if tabs[2].open:
        st.image(get_chart(match_id, "pass_networks"), width="stretch")
        st.caption("Completed passes in each team's longest spell with an unchanged eleven (every "
                   "substitution or red card starts a new spell; the window is in each title). "
                   "Node = average pass location, size = passes made; line width = passes between "
                   "the pair (3+ shown).")

# ── Pressing ─────────────────────────────────────────────────────────────────
with tabs[3]:
    if tabs[3].open:
        st.image(get_chart(match_id, "pressing"), width="stretch")
        st.caption("Tackles, interceptions, challenges and fouls (the PPDA definition; pressures "
                   "excluded). Both teams attack left to right.")

# ── Win probability ──────────────────────────────────────────────────────────
with tabs[4]:
    if tabs[4].open:
        c1, c2 = st.columns([3, 2])
        mode_labels = {"chance_adjusted": "Chance-adjusted", "non_penalty": "Without penalties",
                       "all": "With penalties"}
        mode = c1.radio("Count penalties as", list(mode_labels), index=0, horizontal=True,
                        format_func=mode_labels.get,
                        help="Chance-adjusted: each penalty replaced by the chance that earned it. "
                             "Without: penalties and those chances removed. With: each penalty at ~0.78 xG.")
        n_sims = c2.select_slider("Number of simulations", options=list(range(10_000, 100_001, 10_000)),
                                  value=100_000, format_func=lambda n: f"{n:,}")
        r = get_simulation(match_id, mode, n_sims)
        p = r["probs"]

        cols = st.columns(3)
        for col, (label, value, color) in zip(cols, [
            (f"{home} win", p["home"], colors[home]),
            ("Draw", p["draw"], "white"),
            (f"{away} win", p["away"], colors[away]),
        ]):
            col.markdown(f"<div class='kpi' style='min-height:0'><div class='label'>{label}</div>"
                         f"<div class='vals'><span style='color:{color}'>{value:.1%}</span></div></div>",
                         unsafe_allow_html=True)
        st.write("")
        scope = {"chance_adjusted": "chance-adjusted", "non_penalty": "non-penalty",
                 "all": "incl. penalties"}[mode]
        og = (f" Own goals are simulated as the chance they came from ({r['own_goal_xg'][0]:.2f} – "
              f"{r['own_goal_xg'][1]:.2f} xG)." if any(r["own_goal_xg"]) else "")
        st.markdown(f"Simulated from {r['shots'][0]} + {r['shots'][1]} chances ({scope} xG "
                    f"{r['xg'][0]:.2f} – {r['xg'][1]:.2f}).{og} The real score counted the same way, "
                    f"**{r['real'][0]}–{r['real'][1]}**, came up in **{r['p_real']:.1%}** of runs.")
        if r["notes"]:
            st.caption("How penalties and own goals are valued: " + " · ".join(r["notes"]))
        left, mid, right = st.columns([1, 2, 1])
        mid.image(r["png"], width="stretch")
        mid.caption("Share of simulated matches ending in each score; the outlined cell is the real score.")
        with st.expander("How this model works, and its limits"):
            st.markdown(
                "Every chance is a weighted coin flip that scores with probability = its xG. "
                "Replaying all chances many times gives a distribution of scorelines.\n\n"
                "**Penalties:** *chance-adjusted* replaces each penalty with the chance that earned it. "
                "A foul is valued as a shot from where it happened (a distance/angle model fitted on "
                "World Cup 2022 shots); a handball that blocked a shot is that shot, already counted. "
                "That estimate only knows the location: a player clean through on goal is worth more "
                "than an average shot from the same spot.\n\n"
                "**Own goals** are simulated as the chance they came from, not as a certain goal.\n\n"
                "**Limits:** chances aren't independent (a rebound only exists because the first shot was "
                "saved); game state changes behaviour (a team that leads sits deeper, so a different "
                "score would have produced different shots); xG measures chance quality only, not "
                "finishing or goalkeeping.")
