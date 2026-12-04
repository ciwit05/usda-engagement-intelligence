"""
USDA Web Engagement Intelligence - Streamlit app (Group 8)

Views
  1. Executive Summary          bottom line up front
  2. All USDA Sites             system-wide DAP context + USDA.gov 12-month trends
  3. Traffic Quality            bot vs genuine traffic separation
  4. Predictive Drivers         model performance, ranked drivers, driver effects
  5. User Profiles              profiles, service recommendations, scenario scorer
  6. Content Friction Map       where underserved profiles struggle, content gaps
  7. AI Strategy Assistant      Groq-powered chatbot grounded in the results
  8. Methodology & Data         method summary and downloads

Run locally:  streamlit run app.py
Secrets (.streamlit/secrets.toml or Streamlit Cloud > Settings > Secrets):
  GROQ_API_KEY = "gsk_..."          required for the live assistant
  GROQ_MODEL   = "llama-3.3-70b-versatile"   optional default model
  APP_PASSWORD = "..."              optional; if set, the app asks for it
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
DATA = APP_DIR / "data" / "app"

st.set_page_config(page_title="USDA Web Engagement Intelligence", page_icon="🌾", layout="wide")

# ---------------------------------------------------------------------------
# Design tokens (validated categorical palette; colour follows the entity)
# ---------------------------------------------------------------------------
PAGE_ORDER = ["Homepage", "Press releases", "Radio", "Product of USA", "Loans and grants", "Veterans",
              "Disaster Resource Center"]
PAGE_COLORS = dict(zip(PAGE_ORDER, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]))
TRAFFIC_COLORS = {"Likely human": "#257de0", "Likely automated": "#f47230"}
PROFILE_ORDER = ["Program & Benefit Seekers", "U.S. Desktop Homepage Regulars", "Press & Policy Followers",
                 "International Information Seekers", "U.S. Mobile Homepage Newcomers", "Radio Audience"]
PROFILE_COLORS = dict(zip(PROFILE_ORDER, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]))
TIER_STYLE = {"Well served": ("#0aac23", "✅"), "Partially served": ("#fbb315", "⚠️"), "Underserved": ("#dc3c3d", "🔴")}
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
SCOPED = PAGE_ORDER[:6]

st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1350px;}
h1, h2, h3 {letter-spacing: -0.01em;}
.kpi {border: 1px solid rgba(11,11,11,0.10); border-radius: 10px; padding: 14px 16px; background: #fff; height: 100%;}
.kpi .v {font-size: 1.9rem; font-weight: 700; color: #191919; line-height: 1.1;}
.kpi .l {font-size: 0.86rem; color: #666; margin-top: 4px;}
.card {border: 1px solid rgba(11,11,11,0.10); border-radius: 10px; padding: 14px 16px; background: #fff; margin-bottom: 12px;}
.card h4 {margin: 0 0 4px 0;}
.pill {display:inline-block; padding: 2px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; color:#191919;}
.muted {color:#666; font-size: 0.88rem;}
.bluf {border-left: 4px solid #257de0; padding: 10px 16px; background: #f4f8fd; border-radius: 6px; margin-bottom: 8px;}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Optional password gate
# ---------------------------------------------------------------------------
def secret(name: str, default=None):
    try:
        return st.secrets.get(name, os.environ.get(name, default))
    except Exception:  # no secrets file
        return os.environ.get(name, default)


if secret("APP_PASSWORD"):
    if not st.session_state.get("authed"):
        st.title("USDA Web Engagement Intelligence")
        pw = st.text_input("Access password", type="password")
        if pw and pw == secret("APP_PASSWORD"):
            st.session_state["authed"] = True
            st.rerun()
        elif pw:
            st.error("Incorrect password.")
        st.stop()


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
@st.cache_data
def load():
    # Row data is split into small parts (GitHub's web uploader rejects large data files)
    parts = sorted(DATA.glob("app_rows_part*.csv"), key=lambda p: int(p.stem.split("part")[-1]))
    if not parts:
        st.error("Data files missing: upload data/app/app_rows_part1.csv ... app_rows_part5.csv to the repository.")
        st.stop()
    rows = pd.concat([pd.read_csv(p, parse_dates=["date"]) for p in parts], ignore_index=True)
    for c in ["is_us", "is_bot"] + [c for c in rows if c.startswith("sig_")]:
        rows[c] = rows[c].astype(bool)
    rows["year_month"] = rows["date"].dt.strftime("%Y-%m")
    rows["dow"] = rows["date"].dt.day_name()
    rows["scoped"] = rows["page"] != "Disaster Resource Center"
    rows["traffic_class"] = np.where(rows["is_bot"], "Likely automated", "Likely human")
    t = {n: pd.read_csv(DATA / f"{n}.csv") for n in
         ["bot_summary", "bot_signal_counts", "bot_top_sources", "model_metrics", "feature_importance",
          "driver_effects", "profiles", "profile_page_matrix", "friction_pages", "ai_roadmap"]}
    with open(DATA / "insights.json") as fh:
        t["insights"] = json.load(fh)
    with open(DATA / "dap_systemwide.json") as fh:
        t["dap"] = json.load(fh)
    with open(DATA / "logit_params.json") as fh:
        t["params"] = json.load(fh)
    return rows, t


rows, T = load()


def agg(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    g = df.groupby(by, observed=True).agg(
        sessions=("sessions", "sum"), engaged=("engaged_sessions", "sum"), exits=("exits", "sum"),
        views=("views_x_sessions", "sum"), dur=("duration_x_sessions", "sum"),
        ret=("returning_users", "sum"), users=("total_users", "sum")).reset_index()
    g["engagement_rate"] = g["engaged"] / g["sessions"]
    g["exit_rate"] = g["exits"] / g["sessions"]
    g["views_per_session"] = g["views"] / g["sessions"]
    g["avg_duration_s"] = g["dur"] / g["sessions"]
    g["returning_share"] = g["ret"] / g["users"].replace(0, np.nan)
    return g


def style(fig, height=380, legend=True, pct_y=False):
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=10, r=30, t=85 if legend else 45, b=10),
                      font=dict(color=INK, size=13), title=dict(font=dict(size=15), y=0.98, yanchor="top"),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title_text="") if legend else None,
                      showlegend=legend, hoverlabel=dict(bgcolor="white", font_size=13), bargap=0.25)
    fig.update_xaxes(gridcolor=GRID, linecolor="#c2c2c2", title_font=dict(color=INK2))
    fig.update_yaxes(gridcolor=GRID, linecolor="#c2c2c2", title_font=dict(color=INK2))
    if pct_y:
        fig.update_yaxes(tickformat=".0%")
    # leave room for outside bar labels so they are never clipped
    for tr in fig.data:
        if tr.type == "bar" and getattr(tr, "textposition", None) == "outside":
            vals = []
            for t in fig.data:
                if t.type == "bar":
                    arr = t.x if t.orientation == "h" else t.y
                    if arr is not None:
                        vals += [float(v) for v in arr if v is not None and not pd.isna(v)]
            if vals:
                top = max(vals) * 1.18
                (fig.update_xaxes if tr.orientation == "h" else fig.update_yaxes)(range=[0, top])
            break
    return fig


def kpi(col, value, label):
    col.markdown(f'<div class="kpi"><div class="v">{value}</div><div class="l">{label}</div></div>',
                 unsafe_allow_html=True)


def show_table(df: pd.DataFrame, label="View data", pct_cols=(), int_cols=()):
    with st.expander(label):
        d = df.copy()
        for c in pct_cols:
            if c in d:
                d[c] = (100 * d[c]).round(1).astype(str) + "%"
        for c in int_cols:
            if c in d:
                d[c] = d[c].round(0).astype("Int64").map("{:,}".format)
        st.dataframe(d, width="stretch", hide_index=True)


fmt_m = lambda x: f"{x / 1e6:.1f}M" if x >= 1e6 else f"{x / 1e3:.0f}K"
fmt_p = lambda x: f"{100 * x:.0f}%"

# ---------------------------------------------------------------------------
# Sidebar: navigation + global filters
# ---------------------------------------------------------------------------
VIEWS = ["Executive Summary", "All USDA Sites", "Traffic Quality (Bots)", "Predictive Drivers",
         "User Profiles & Services", "Content Friction Map", "AI Strategy Assistant", "Methodology & Data"]
with st.sidebar:
    st.markdown("### 🌾 USDA Web Engagement\n**Group 8 · Final Project**")
    view = st.radio("View", VIEWS, label_visibility="collapsed")
    st.divider()
    st.markdown("**Filters** (USDA.gov page views)")
    traffic = st.radio("Traffic", ["Genuine visitors only", "All traffic", "Automated only"], index=0)
    dmin, dmax = rows["date"].min().date(), rows["date"].max().date()
    dr = st.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)
    devices = st.multiselect("Device", ["desktop", "mobile", "tablet / other"],
                             default=["desktop", "mobile", "tablet / other"])
    origin = st.radio("Visitor origin", ["All", "United States", "International"], horizontal=True)
    st.caption("Data: GSA Digital Analytics Program, USDA.gov, 8 Sep 2025 – 8 Sep 2026.")


def filtered(df=rows, include_benchmark=True):
    d = df
    if traffic == "Genuine visitors only":
        d = d[~d["is_bot"]]
    elif traffic == "Automated only":
        d = d[d["is_bot"]]
    if isinstance(dr, (tuple, list)) and len(dr) == 2:
        d = d[(d["date"].dt.date >= dr[0]) & (d["date"].dt.date <= dr[1])]
    d = d[d["device"].isin(devices)]
    if origin == "United States":
        d = d[d["is_us"]]
    elif origin == "International":
        d = d[~d["is_us"]]
    if not include_benchmark:
        d = d[d["scoped"]]
    return d


INS = T["insights"]
PROF = T["profiles"].set_index("name").loc[PROFILE_ORDER].reset_index()
BOT = T["bot_summary"].rename(columns={T["bot_summary"].columns[0]: "page"})
MET = T["model_metrics"]
IMP = T["feature_importance"]


# ===========================================================================
# 1. Executive summary
# ===========================================================================
def view_summary():
    st.title("USDA.gov web engagement: what drives successful self-service")
    st.caption("Two-layer assessment of 2026 web usage: system-wide context for all USDA sites, "
               "and a predictive analysis of six USDA.gov pages.")
    allp = BOT[BOT["page"] == "All scoped pages"].iloc[0]
    m1 = MET[(MET["model"] == "M1 Logistic regression") & MET["validation"].str.startswith("5-fold")].iloc[0]
    p5 = PROF[PROF["id"] == "P5"].iloc[0]
    c = st.columns(4)
    kpi(c[0], fmt_m(allp["sessions_all"]), "sessions on the six scoped pages (12 months)")
    kpi(c[1], fmt_p(allp["flagged_share"]), "of sessions look automated (Radio alone: 92%)")
    kpi(c[2], f'{fmt_p(allp["engagement_all"])} → {fmt_p(allp["engagement_human"])}',
        "engagement once bots are removed")
    kpi(c[3], f'+{m1["auc_lift_vs_page_only"]:.2f} AUC', "predictive lift over a page-only model")
    st.markdown("#### Bottom line up front")
    st.markdown(f"""
<div class="bluf"><b>1. More than half of the measured traffic is not people.</b> {fmt_p(allp['flagged_share'])} of sessions on the six pages carry automated signatures, mostly Radio traffic from Singapore and China. Unfiltered dashboards understate real engagement by about {allp['engagement_change_pts']:.0f} points.</div>
<div class="bluf"><b>2. What a visitor came for matters most, then familiarity.</b> Page visited is the strongest predictor of an engaged session, then returning-visitor share, then visitor region and device. Newcomers, phone users and international visitors are the least well served.</div>
<div class="bluf"><b>3. The largest opportunity is the U.S. mobile Homepage newcomer.</b> {fmt_p(p5['share_of_human_sessions'])} of genuine sessions engage at {fmt_p(p5['engagement_rate'])} (dropping to {fmt_p(p5['engagement_oct_2025'])} during the Oct-2025 shutdown/SNAP surge). A mobile AI answer box with event-driven top tasks could recover about {fmt_m(p5['recoverable_engaged_sessions'])} engaged sessions a year.</div>
<div class="bluf"><b>4. Program pages show what good looks like.</b> Loans and grants engages 75% of genuine visitors, close to the Disaster Resource Center benchmark (81%): task-first content with a clear next step. Copy that pattern and add a guided program finder.</div>
""", unsafe_allow_html=True)

    c1, c2 = st.columns([1.15, 1])
    with c1:
        d = PROF.copy()
        d["label"] = d["id"] + " " + d["name"]
        fig = px.bar(d.sort_values("recoverable_engaged_sessions"), x="recoverable_engaged_sessions", y="label",
                     orientation="h", color="name", color_discrete_map=PROFILE_COLORS,
                     text=d.sort_values("recoverable_engaged_sessions")["recoverable_engaged_sessions"].map(fmt_m),
                     title="Where to act first: engaged sessions recoverable per year, by profile",
                     labels={"recoverable_engaged_sessions": "Engaged sessions recoverable (to 75%)", "label": ""})
        fig.update_traces(textposition="outside", cliponaxis=False)
        st.plotly_chart(style(fig, 360, legend=False), width="stretch")
    with c2:
        st.markdown("#### Recommended actions, in priority order")
        for _, r in PROF.sort_values("priority_rank").iterrows():
            colr, icon = TIER_STYLE[r["service_tier"]]
            st.markdown(f"**{int(r['priority_rank'])}. {r['name']}**: {r['service']}  \n"
                        f"<span class='muted'>{icon} {r['service_tier']} · {fmt_p(r['engagement_rate'])} engaged · "
                        f"{fmt_p(r['share_of_human_sessions'])} of genuine sessions</span>", unsafe_allow_html=True)
    st.info("Use the sidebar to move through the analysis. The **AI Strategy Assistant** answers questions about "
            "any profile, page or recommendation.")


# ===========================================================================
# 2. All USDA sites (system-wide)
# ===========================================================================
def view_systemwide():
    st.title("All USDA sites: traffic and visitor characteristics")
    dap = T["dap"]
    st.caption("Department-wide context comes from the public GSA Digital Analytics Program feed "
               "(rolling 30-day windows). USDA.gov page detail below comes from the 12-month project extract.")
    dom = pd.DataFrame(dap["top_domains"]["data"], columns=["domain", "visits"])
    src = pd.DataFrame(dap["traffic_sources"]["data"], columns=["channel", "source", "visits"])
    ctry = pd.DataFrame(dap["countries"]["data"], columns=["country", "active_users"])
    dev = pd.DataFrame(dap["devices"]["data"], columns=["device", "active_users"])
    c = st.columns(4)
    kpi(c[0], fmt_m(dom["visits"].sum()), f"visits to the top 30 USDA domains (30 days to {dap['top_domains']['taken_at']})")
    kpi(c[1], f"#{int(dom.index[dom['domain'] == 'usda.gov'][0]) + 1}", "USDA.gov rank among USDA domains")
    ch = src.groupby("channel")["visits"].sum()
    kpi(c[2], fmt_p(ch["Direct"] / ch.sum()), "of top-source visits arrive 'direct' (bots often do)")
    kpi(c[3], fmt_m(ch.get("AI Assistant", 0)), "visits referred by ChatGPT in 30 days")

    c1, c2 = st.columns(2)
    with c1:
        d = dom.head(15).iloc[::-1]
        fig = px.bar(d, x="visits", y="domain", orientation="h", text=d["visits"].map(fmt_m),
                     title="Top 15 USDA domains by visits, last 30 days (USDA.gov highlighted)",
                     labels={"domain": "", "visits": "Visits"})
        fig.update_traces(marker_color=["#257de0" if x == "usda.gov" else "#9dc8f7" for x in d["domain"]],
                          textposition="outside", cliponaxis=False)
        fig.update_yaxes(categoryorder="array", categoryarray=list(d["domain"]))
        st.plotly_chart(style(fig, 460, legend=False), width="stretch")
        show_table(dom, int_cols=["visits"])
    with c2:
        chd = ch.sort_values().reset_index()
        fig = px.bar(chd, x="visits", y="channel", orientation="h", text=chd["visits"].map(fmt_m),
                     title=f"How visitors arrive (top 20 sources by channel, to {dap['traffic_sources']['taken_at']})",
                     labels={"channel": "", "visits": "Visits"}, color_discrete_sequence=["#257de0"])
        fig.update_traces(textposition="outside", cliponaxis=False)
        st.plotly_chart(style(fig, 460, legend=False), width="stretch")
        show_table(src, int_cols=["visits"])
    c1, c2 = st.columns(2)
    with c1:
        d = ctry.iloc[::-1]
        fig = px.bar(d, x="active_users", y="country", orientation="h", color_discrete_sequence=["#257de0"],
                     title="Top 15 visitor countries, all USDA sites (active users, 30 days)",
                     labels={"country": "", "active_users": "Active users"})
        st.plotly_chart(style(fig, 430, legend=False), width="stretch")
        st.caption("Vietnam, Singapore and China rank 2nd to 4th, the same countries behind automated "
                   "traffic on USDA.gov.")
    with c2:
        dev["share"] = dev["active_users"] / dev["active_users"].sum()
        fig = px.bar(dev, x="device", y="share", text=dev["share"].map(lambda v: f"{100 * v:.1f}%"),
                     color_discrete_sequence=["#257de0"], title="Device mix, all USDA sites (active users, 30 days)",
                     labels={"device": "", "share": "Share of active users"})
        fig.update_traces(textposition="outside", cliponaxis=False)
        st.plotly_chart(style(fig, 430, legend=False, pct_y=True), width="stretch")

    st.divider()
    st.subheader("USDA.gov: 12-month trends on the project pages")
    st.caption(f"Filters applied: {traffic.lower()}, device and origin from the sidebar.")
    d = filtered()
    m = agg(d, ["year_month", "page"])
    fig = px.line(m, x="year_month", y="sessions", color="page", category_orders={"page": PAGE_ORDER},
                  color_discrete_map=PAGE_COLORS, markers=True, log_y=True,
                  title="Monthly sessions by page (log scale)", labels={"year_month": "", "sessions": "Sessions"})
    fig.update_traces(line_width=2, marker_size=8)
    st.plotly_chart(style(fig, 420), width="stretch")
    st.caption("Homepage spiked about 7x in Oct 2025 (federal shutdown, SNAP benefit news); it was real U.S. "
               "traffic. Radio jumped from about 70K to 3.3M sessions in Jul 2026; nearly all of it was automated "
               "(switch the Traffic filter to compare).")
    show_table(m[["year_month", "page", "sessions", "engagement_rate"]], pct_cols=["engagement_rate"], int_cols=["sessions"])

    c1, c2 = st.columns(2)
    with c1:
        g = agg(d, ["page", "device"])
        g["share"] = g["sessions"] / g.groupby("page")["sessions"].transform("sum")
        fig = px.bar(g, x="share", y="page", color="device", orientation="h",
                     category_orders={"page": PAGE_ORDER, "device": ["desktop", "mobile", "tablet / other"]},
                     color_discrete_sequence=["#257de0", "#f47230", "#00b894"],
                     title="Device mix by page", labels={"page": "", "share": "Share of sessions"})
        fig.update_xaxes(tickformat=".0%")
        st.plotly_chart(style(fig, 380), width="stretch")
    with c2:
        g = agg(d, ["page", "region"]) if "region" in d else None
        g["share"] = g["sessions"] / g.groupby("page")["sessions"].transform("sum")
        fig = px.bar(g, x="share", y="page", color="region", orientation="h",
                     category_orders={"page": PAGE_ORDER, "region": ["United States", "U.S. territories", "Canada & Europe",
                                                                     "Asia-Pacific", "Latin America", "Middle East & Africa / other"]},
                     color_discrete_sequence=["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"],
                     title="Visitor region by page", labels={"page": "", "share": "Share of sessions"})
        fig.update_xaxes(tickformat=".0%")
        st.plotly_chart(style(fig, 380), width="stretch")
    p = agg(d, ["page"]).set_index("page").reindex(PAGE_ORDER).dropna(subset=["sessions"]).reset_index()
    show_table(p[["page", "sessions", "engagement_rate", "exit_rate", "views_per_session", "avg_duration_s", "returning_share"]],
               "Page profile table", pct_cols=["engagement_rate", "exit_rate", "returning_share"], int_cols=["sessions"])


# ===========================================================================
# 3. Traffic quality
# ===========================================================================
SIG_LABELS = {
    "sig_ultra_short": "Visit under 5 s", "sig_no_return": "No returning visitors",
    "sig_phantom_views": "Sessions without page views", "sig_crawler_depth": "Crawler-like depth",
    "sig_volume_spike": "Volume spike >10x", "sig_desktop_monoculture": "Foreign all-desktop traffic",
    "sig_instant_exit": "Single-page instant exit",
}


def view_bots():
    st.title("Traffic quality: separating genuine visitors from bots")
    allp = BOT[BOT["page"] == "All scoped pages"].iloc[0]
    c = st.columns(4)
    kpi(c[0], fmt_p(allp["flagged_share"]), "of scoped sessions flagged as likely automated")
    kpi(c[1], fmt_m(allp["sessions_human"]), "genuine sessions kept for modelling")
    r = BOT.set_index("page")
    kpi(c[2], fmt_p(r.loc["Radio", "flagged_share"]), "of Radio sessions look automated")
    kpi(c[3], f"{fmt_p(allp['engagement_all'])} → {fmt_p(allp['engagement_human'])}", "pooled engagement, before → after")

    with st.expander("How a session row is classified", expanded=False):
        st.markdown("""
The extract is aggregated (page × day × country × device), so we flag **rows whose behaviour looks automated**; there is no IP or browser data to identify individual bots.

* **Seven warning signs**: visits under 5 s · almost no returning visitors · sessions without page views · crawler-like depth (>8 pages or >30 min) · volume spike >10× the usual level · a foreign country sending ≥97% desktop traffic · single-page visits that nearly all exit.
* **Rule flag**: 2+ independent signs. "Under 5 s" and "instant exit" count once, because one real person bouncing produces both.
* **Anomaly flag**: an Isolation Forest marks the row as unusual *and* it shows a behavioural sign.
* **Volume alone never flags a row.** The Oct-2025 shutdown/SNAP surge (long visits, 20% returning) stays human.
* Bounce and engagement rate are *not* used as signals, so filtering does not bias the model target.
""")
    c1, c2 = st.columns(2)
    b = BOT[BOT["page"].isin(PAGE_ORDER)].copy()
    with c1:
        long = pd.concat([b.assign(cls="Likely human", s=b["sessions_human"]),
                          b.assign(cls="Likely automated", s=b["sessions_all"] - b["sessions_human"])])
        long["share"] = long["s"] / long["sessions_all"]
        fig = px.bar(long, y="page", x="share", color="cls", orientation="h", color_discrete_map=TRAFFIC_COLORS,
                     category_orders={"page": PAGE_ORDER, "cls": ["Likely human", "Likely automated"]},
                     title="Share of sessions flagged, by page", labels={"page": "", "share": "Share of sessions"},
                     custom_data=["s"])
        fig.update_traces(hovertemplate="%{y}<br>%{x:.1%} · %{customdata[0]:,.0f} sessions")
        fig.update_xaxes(tickformat=".0%")
        st.plotly_chart(style(fig, 380), width="stretch")
    with c2:
        long = pd.concat([b.assign(view="All traffic", rate=b["engagement_all"]),
                          b.assign(view="Genuine visitors only", rate=b["engagement_human"])])
        fig = px.bar(long, y="page", x="rate", color="view", barmode="group", orientation="h",
                     color_discrete_map={"All traffic": "#f47230", "Genuine visitors only": "#257de0"},
                     category_orders={"page": PAGE_ORDER}, text=long["rate"].map(fmt_p),
                     title="Engagement rate before and after removing bots", labels={"page": "", "rate": "Engagement rate"})
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_xaxes(tickformat=".0%", range=[0, 1])
        st.plotly_chart(style(fig, 380), width="stretch")
    st.caption("Even after filtering, genuine Radio visitors engage at only 29%. Some bots (e.g. Singapore Radio "
               "traffic) fire engagement events in 3-second visits, which is why engagement alone cannot detect bots.")
    show_table(b[["page", "sessions_all", "sessions_human", "flagged_share", "engagement_all", "engagement_human",
                  "engagement_change_pts"]], pct_cols=["flagged_share", "engagement_all", "engagement_human"],
               int_cols=["sessions_all", "sessions_human"])

    c1, c2 = st.columns(2)
    with c1:
        page = st.selectbox("Page", PAGE_ORDER, index=2)
        d = rows[rows["page"] == page]
        m = d.groupby(["year_month", "traffic_class"])["sessions"].sum().reset_index()
        fig = px.bar(m, x="year_month", y="sessions", color="traffic_class", color_discrete_map=TRAFFIC_COLORS,
                     category_orders={"traffic_class": ["Likely human", "Likely automated"]},
                     title=f"{page}: monthly sessions by traffic class", labels={"year_month": "", "sessions": "Sessions"})
        st.plotly_chart(style(fig, 380), width="stretch")
    with c2:
        tb = T["bot_top_sources"].copy()
        tb["label"] = tb["page"] + " · " + tb["country"]
        fig = px.bar(tb.iloc[::-1], x="sessions", y="label", orientation="h", color="page",
                     color_discrete_map=PAGE_COLORS, title="Largest sources of automated sessions",
                     labels={"label": "", "sessions": "Automated sessions"})
        st.plotly_chart(style(fig, 440), width="stretch")
    sig = rows[rows["is_bot"]]
    sc = pd.DataFrame({"signal": [SIG_LABELS[s] for s in SIG_LABELS],
                       "automated sessions showing it": [sig.loc[sig[s], "sessions"].sum() for s in SIG_LABELS]})
    sc["share of automated sessions"] = sc["automated sessions showing it"] / sig["sessions"].sum()
    sc = sc.sort_values("share of automated sessions")
    fig = px.bar(sc, x="share of automated sessions", y="signal", orientation="h", color_discrete_sequence=["#f47230"],
                 text=sc["share of automated sessions"].map(fmt_p), title="Which warning signs the flagged traffic shows",
                 labels={"signal": ""})
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_xaxes(tickformat=".0%", range=[0, 1.1])
    st.plotly_chart(style(fig, 340, legend=False), width="stretch")


# ===========================================================================
# 4. Predictive drivers
# ===========================================================================
def view_drivers():
    st.title("Predictive drivers of engagement and self-service")
    st.markdown("**Question:** for a genuine visitor, which factors predict whether the session is *engaged* "
                "(stayed over 10 s, viewed 2+ pages or completed a key event), our proxy for effective self-service?")
    cv = MET[MET["validation"].str.startswith("5-fold")].set_index("model")
    th = MET[MET["validation"].str.startswith("Temporal")].set_index("model")
    c = st.columns(4)
    kpi(c[0], f'{cv.loc["M1 Logistic regression", "auc_mean"]:.3f}', "AUC, selected logistic model (5-fold CV by date)")
    kpi(c[1], f'+{cv.loc["M1 Logistic regression", "auc_lift_vs_page_only"]:.3f}', "AUC lift over page-only baseline")
    kpi(c[2], f'{th.loc["M1 Logistic regression", "auc_mean"]:.3f}', "AUC on unseen months (Jun–Sep 2026)")
    kpi(c[3], "7", "candidate predictors tested")

    c1, c2 = st.columns([1, 1])
    with c1:
        imp = IMP[IMP["model"] == "M1 Logistic regression"].sort_values("mean")
        fig = px.bar(imp, x="mean", y="label", orientation="h", error_x="std", color_discrete_sequence=["#257de0"],
                     text=imp["rank"].map(lambda r: f"#{r}"),
                     title="Ranked drivers: drop in AUC when each factor is scrambled",
                     labels={"label": "", "mean": "AUC drop (higher = more important)"})
        fig.update_traces(textposition="inside", insidetextanchor="start", textfont_color="white")
        st.plotly_chart(style(fig, 400, legend=False), width="stretch")
        st.caption("Permutation importance averaged over 5 date-grouped folds; whiskers = ±1 SD. The gradient "
                   "boosting check ranks the same top two factors.")
    with c2:
        mm = MET.copy()
        fig = px.bar(mm, x="model", y="auc_mean", color="validation", barmode="group",
                     color_discrete_sequence=["#257de0", "#f47230"], text=mm["auc_mean"].map(lambda v: f"{v:.3f}"),
                     title="Model comparison (session-weighted ROC AUC)", labels={"model": "", "auc_mean": "AUC"})
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_yaxes(range=[0.5, 0.7])
        st.plotly_chart(style(fig, 400), width="stretch")
        st.caption("Logistic regression is selected: best cross-validated AUC and log loss, and stable across folds. "
                   "Gradient boosting does not beat it consistently, so the effects are mostly additive.")
    show_table(MET[["validation", "model", "auc_mean", "auc_std", "log_loss_mean", "brier_mean", "auc_lift_vs_page_only"]].round(4),
               "Model validation table")

    st.subheader("How each driver moves engagement")
    st.caption("Model-adjusted effect: average predicted engagement if every genuine session had this value, "
               "holding the other factors at their observed mix.")
    eff = T["driver_effects"]
    opts = {r["label"]: r["feature"] for _, r in IMP[IMP["model"] == "M1 Logistic regression"].sort_values("rank").iterrows()}
    pick = st.selectbox("Driver", list(opts.keys()))
    f = opts[pick]
    e = eff[eff["feature"] == f].copy()
    if f in ("returning_share", "demand_index"):
        e["level"] = e["level"].astype(float)
        xlab = "Returning-visitor share" if f == "returning_share" else "Demand index (log of sessions vs normal day)"
        fig = px.line(e, x="level", y="pred_engagement", markers=True, color_discrete_sequence=["#257de0"],
                      labels={"level": xlab, "pred_engagement": "Predicted engagement"}, title=pick)
        fig.update_traces(line_width=2, marker_size=9)
        if f == "returning_share":
            fig.update_xaxes(tickformat=".0%")
    else:
        if f == "month_name":
            order = ["Sep", "Oct", "Nov", "Dec", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug"]
        elif f == "dow":
            order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        else:
            order = list(e.sort_values("pred_engagement", ascending=False)["level"])
        long = pd.concat([e.assign(kind="Model-adjusted", v=e["pred_engagement"]),
                          e.assign(kind="Observed", v=e["observed_engagement"])])
        fig = px.bar(long, x="level", y="v", color="kind", barmode="group", category_orders={"level": order},
                     color_discrete_map={"Model-adjusted": "#257de0", "Observed": "#9dc8f7"},
                     text=long["v"].map(fmt_p), labels={"level": "", "v": "Engagement rate"}, title=pick)
        fig.update_traces(textposition="outside", cliponaxis=False)
    st.plotly_chart(style(fig, 400, pct_y=True), width="stretch")
    notes = {
        "page": "Intent dominates. Loans and grants and Veterans engage far above Radio, Press releases and Product of USA, even after adjusting for who visits.",
        "returning_share": "Familiarity is the second-strongest driver: each extra 10 points of returning visitors adds about 2.7 points of engagement. Newcomers are underserved.",
        "region": "Visitors from Asia-Pacific and Europe engage about 6 points below U.S. visitors after adjustment, consistent with language and relevance gaps.",
        "device": "Phones engage about 6 points below desktops after adjustment. Observed gaps are widest on Product of USA, Loans and grants and the Homepage (11-15 points).",
        "dow": "Saturdays run about 7 points below Mon–Wed: weekend visitors find less help.",
        "month_name": "Seasonal effects are modest; June and April are strongest, October weakest (the shutdown surge).",
        "demand_index": "Busy days do not, by themselves, lower engagement: the October dip is explained by who arrived (newcomers on phones), not by volume.",
    }
    st.info(notes.get(f, ""))

    st.subheader("What separates well-served from underserved visitors")
    c1, c2 = st.columns(2)
    c1.markdown("""**Well served (≥65% engaged)**
- Arrive with a specific task (loans, grants, veterans' programs)
- Returning, familiar with USDA's structure
- In the U.S.; desktop or tablet
- Weekday visits""")
    c2.markdown("""**Underserved (<50–55% engaged)**
- Arrive at a general page (Homepage, Radio) without a clear task path
- First-time visitors, especially during news surges
- On phones; outside the U.S.
- Weekends""")


# ===========================================================================
# 5. Profiles & services
# ===========================================================================
def score(page, device, region, month, dow, ret, demand=0.0):
    p = T["params"]
    z = p["intercept"]
    for f, v in [("page", page), ("device", device), ("region", region), ("month_name", month), ("dow", dow)]:
        z += p["categorical"][f].get(v, 0.0)
    for f, v in [("returning_share", ret), ("demand_index", demand)]:
        n = p["numeric"][f]
        z += n["coef"] * (v - n["mean"]) / n["scale"]
    return 1 / (1 + math.exp(-z))


def profile_for(page, device, region):
    us = region in ("United States", "U.S. territories")
    if page == "Radio":
        return "Radio Audience"
    if page in ("Loans and grants", "Veterans", "Product of USA") and us:
        return "Program & Benefit Seekers"
    if not us:
        return "International Information Seekers"
    if page == "Press releases":
        return "Press & Policy Followers"
    return "U.S. Mobile Homepage Newcomers" if device != "desktop" else "U.S. Desktop Homepage Regulars"


def view_profiles():
    st.title("User profiles and recommended services")
    st.caption("Profiles are built from the ranked drivers (page intent, then region, device and familiarity). "
               "They are mutually exclusive and cover every genuine session on the six pages.")
    d = PROF.copy()
    fig = px.scatter(d, x="share_of_human_sessions", y="engagement_rate", size="sessions", color="name",
                     color_discrete_map=PROFILE_COLORS, size_max=46, text="id",
                     labels={"share_of_human_sessions": "Share of genuine sessions", "engagement_rate": "Engagement rate (self-service success)"},
                     title="Profiles: size vs self-service success (bubble = sessions)")
    fig.add_hline(y=0.75, line_dash="dot", line_color=INK2, annotation_text="Loans and grants level (75%)",
                  annotation_font_color=INK2)
    fig.update_traces(textposition="middle center", textfont_color="white", marker_line_color="white", marker_line_width=2)
    fig.update_xaxes(tickformat=".0%")
    st.plotly_chart(style(fig, 440, pct_y=True), width="stretch")

    for i in range(0, len(d), 2):
        cols = st.columns(2)
        for col, (_, r) in zip(cols, d.iloc[i:i + 2].iterrows()):
            colr, icon = TIER_STYLE[r["service_tier"]]
            col.markdown(f"""
<div class="card" style="border-top: 4px solid {PROFILE_COLORS[r['name']]}">
<h4>{r['id']} · {r['name']}</h4>
<span class="pill" style="background:{colr}33">{icon} {r['service_tier']}</span>
<span class="pill" style="background:#efefef">Priority #{int(r['priority_rank'])}</span>
<p class="muted" style="margin-top:8px">{r['who']}<br><i>Rule:</i> {r['rule']}</p>
<p><b>{fmt_p(r['share_of_human_sessions'])}</b> of genuine sessions · <b>{fmt_p(r['engagement_rate'])}</b> engaged
(model {fmt_p(r['predicted_engagement'])}) · exit {fmt_p(r['exit_rate'])} · {fmt_p(r['mobile_share'])} mobile ·
newcomer days {fmt_p(r['engagement_new_heavy_days'])} vs returning days {fmt_p(r['engagement_returning_heavy_days'])}</p>
<p><b>Recommended service: {r['service']}</b><br>{r['action']}</p>
<p class="muted">AI fit: {r['ai_fit']}</p>
</div>""", unsafe_allow_html=True)
    show_table(d[["id", "name", "sessions", "share_of_human_sessions", "engagement_rate", "predicted_engagement",
                  "exit_rate", "returning_share", "mobile_share", "service_tier", "recoverable_engaged_sessions",
                  "priority_rank", "service"]],
               "Profile table", pct_cols=["share_of_human_sessions", "engagement_rate", "predicted_engagement",
                                          "exit_rate", "returning_share", "mobile_share"],
               int_cols=["sessions", "recoverable_engaged_sessions"])

    st.subheader("Scenario scorer: which profile is this visitor, and what should USDA offer?")
    c = st.columns(6)
    page = c[0].selectbox("Page", SCOPED, index=0)
    device = c[1].selectbox("Device", ["mobile", "desktop", "tablet / other"])
    region = c[2].selectbox("Region", ["United States", "U.S. territories", "Canada & Europe", "Asia-Pacific",
                                       "Latin America", "Middle East & Africa / other"])
    month = c[3].selectbox("Month", ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], index=9)
    dow = c[4].selectbox("Day", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"], index=5)
    ret = c[5].slider("Returning share", 0.0, 0.7, 0.2, 0.05)
    p = score(page, device, region, month, dow, ret)
    prof = profile_for(page, device, region)
    r = PROF.set_index("name").loc[prof]
    a, b = st.columns([1, 2])
    kpi(a, fmt_p(p), "predicted chance this session is engaged")
    b.markdown(f"**Profile:** {prof} ({r['id']})  \n**Recommended service:** {r['service']}  \n{r['action']}")


# ===========================================================================
# 6. Friction map
# ===========================================================================
def view_friction():
    st.title("Content friction map")
    st.caption("Where engagement breaks down on each page, for which visitors, and the content gap behind it. "
               "Genuine visitors only; benchmark = Disaster Resource Center.")
    d = rows[~rows["is_bot"]]
    if isinstance(dr, (tuple, list)) and len(dr) == 2:
        d = d[(d["date"].dt.date >= dr[0]) & (d["date"].dt.date <= dr[1])]
    segs = {
        "All visitors": d,
        "Desktop": d[d["device"] == "desktop"], "Mobile / tablet": d[d["device"] != "desktop"],
        "U.S.": d[d["is_us"]], "International": d[~d["is_us"]],
        "Newcomer-heavy days": d[(d["returning_users"] / d["total_users"].replace(0, np.nan)) < 0.25],
        "Returning-heavy days": d[(d["returning_users"] / d["total_users"].replace(0, np.nan)) >= 0.25],
        "Weekend": d[d["dow"].isin(["Saturday", "Sunday"])],
    }
    recs = []
    for s, sd in segs.items():
        g = agg(sd, ["page"])
        g["segment"] = s
        recs.append(g)
    h = pd.concat(recs)
    h = h[h["sessions"] >= 200]
    metric = st.radio("Metric", ["Engagement rate", "Exit rate"], horizontal=True)
    col = "engagement_rate" if metric == "Engagement rate" else "exit_rate"
    pv = h.pivot(index="page", columns="segment", values=col).reindex(PAGE_ORDER)[list(segs)]
    scale = [[0, "#dc3c3d"], [0.5, "#efefef"], [1, "#257de0"]] if col == "engagement_rate" else [[0, "#257de0"], [0.5, "#efefef"], [1, "#dc3c3d"]]
    fig = go.Figure(go.Heatmap(z=pv.values, x=pv.columns, y=pv.index, colorscale=scale, zmid=0.6 if col == "engagement_rate" else 0.65,
                               text=[[("" if pd.isna(v) else f"{100 * v:.0f}%") for v in row] for row in pv.values],
                               texttemplate="%{text}", hovertemplate="%{y} · %{x}<br>" + metric + ": %{z:.1%}<extra></extra>",
                               colorbar=dict(tickformat=".0%", title="")))
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(title=f"{metric} by page and visitor segment (blue = better, red = friction)")
    st.plotly_chart(style(fig, 440, legend=False), width="stretch")
    st.caption("Cells with fewer than 200 sessions are left blank.")

    st.subheader("Friction points and content gaps by page")
    fp = T["friction_pages"].set_index("page").reindex(PAGE_ORDER).reset_index()
    for _, r in fp.iterrows():
        bench = r["page"] == "Disaster Resource Center"
        with st.expander(f"{'⭐ ' if bench else ''}{r['page']}: {fmt_p(r['engagement_rate'])} engaged · exit {fmt_p(r['exit_rate'])}"
                         f"{'' if bench else f' · {r.gap_vs_benchmark_pts:+.0f} pts vs benchmark'}", expanded=not bench and r["engagement_rate"] < 0.6):
            c1, c2, c3, c4 = st.columns(4)
            kpi(c1, fmt_p(r["engagement_desktop"]), "desktop engagement")
            kpi(c2, fmt_p(r["engagement_mobile"]), "mobile engagement")
            kpi(c3, fmt_p(r["engagement_intl"]), "international engagement")
            kpi(c4, fmt_p(r["automated_share"]), "of raw sessions automated")
            st.markdown(f"**Friction:** {r['friction_points']}  \n**Content gap:** {r['content_gap']}")

    st.subheader("Profiles × pages")
    mt = T["profile_page_matrix"]
    mt = mt[mt["sessions"] >= 200]
    pv = mt.pivot(index="profile", columns="page", values="engagement_rate").reindex(PROFILE_ORDER)
    pv = pv[[p for p in SCOPED if p in pv.columns]]
    fig = go.Figure(go.Heatmap(z=pv.values, x=pv.columns, y=pv.index, colorscale=[[0, "#dc3c3d"], [0.5, "#efefef"], [1, "#257de0"]],
                               zmid=0.6, text=[[("" if pd.isna(v) else f"{100 * v:.0f}%") for v in row] for row in pv.values],
                               texttemplate="%{text}", hovertemplate="%{y} on %{x}<br>Engagement %{z:.1%}<extra></extra>",
                               colorbar=dict(tickformat=".0%")))
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(title="Engagement rate by profile and page")
    st.plotly_chart(style(fig, 360, legend=False), width="stretch")


# ===========================================================================
# 7. AI strategy assistant (Groq)
# ===========================================================================
def build_context() -> str:
    """Compact, factual briefing for the model (kept small for Groq rate limits)."""
    i = INS
    L = [f"DATA: {i['data']['source']}. Grain: {i['data']['grain']}. Scoped pages: {', '.join(i['data']['pages'])}; "
         f"benchmark: {i['data']['benchmark']}. Sessions: {i['data']['scoped_sessions_all']:,} total, "
         f"{i['data']['scoped_sessions_human']:,} genuine after bot filtering."]
    L.append(f"BOT FILTERING: {i['bot_filtering']['method']}")
    for r in i["bot_filtering"]["by_page"]:
        L.append(f"- {r['page']}: {r['flagged_share']:.0%} automated; engagement {r['engagement_all']:.0%} raw -> "
                 f"{r['engagement_human']:.0%} genuine.")
    L.append("Largest automated sources: " + "; ".join(f"{r['page']}/{r['country']} {r['sessions']:,}"
                                                         for r in i["bot_filtering"]["top_automated_sources"][:6]))
    m = [r for r in i["model"]["metrics"]]
    L.append(f"MODEL: target = {i['model']['target']}. Selected {i['model']['selected']}. Leakage exclusions: "
             f"{', '.join(i['model']['excluded_for_leakage'])}. Validation: " +
             "; ".join(f"{r['model']} [{r['validation']}] AUC {r['auc_mean']:.3f}" for r in m) +
             f". Limitation: {i['model']['limitation']}")
    L.append("RANKED DRIVERS (AUC drop when scrambled): " +
             "; ".join(f"#{r['rank']} {r['label']} ({r['auc_drop']:.3f})" for r in i["model"]["ranked_drivers"]))
    eff = pd.DataFrame(i["model"]["driver_effects"])
    for f in ["page", "device", "region"]:
        e = eff[eff["feature"] == f]
        L.append(f"Adjusted engagement by {f}: " + ", ".join(f"{a} {b:.0%}" for a, b in zip(e["level"], e["pred_engagement"])))
    e = eff[eff["feature"] == "returning_share"]
    L.append("Returning share effect: " + ", ".join(f"{float(a):.0%}->{b:.0%}" for a, b in zip(e["level"], e["pred_engagement"])))
    L.append("Day of week: Saturday about 7 pts below Mon-Wed (model-adjusted). Demand surges alone have ~no effect.")
    L.append("USER PROFILES (mutually exclusive, genuine sessions):")
    for r in i["profiles"]:
        L.append(f"- {r['id']} {r['name']} [{r['rule']}]: {r['share_of_human_sessions']:.0%} of sessions, engagement "
                 f"{r['engagement_rate']:.0%} (tier {r['service_tier']}), exit {r['exit_rate']:.0%}, mobile {r['mobile_share']:.0%}, "
                 f"newcomer-days {r['engagement_new_heavy_days']:.0%} vs returning-days {r['engagement_returning_heavy_days']:.0%}, "
                 f"Oct-2025 {r['engagement_oct_2025']:.0%}. Priority #{r['priority_rank']} "
                 f"({r['recoverable_engaged_sessions']:,.0f} engaged sessions recoverable to 75%). Who: {r['who']} "
                 f"SERVICE: {r['service']}. ACTION: {r['action']} AI fit: {r['ai_fit']}")
    L.append("FRICTION MAP BY PAGE (genuine visitors):")
    for r in i["friction_pages"]:
        L.append(f"- {r['page']}: engaged {r['engagement_rate']:.0%}, exit {r['exit_rate']:.0%}, desktop {r['engagement_desktop']:.0%} / "
                 f"mobile {r['engagement_mobile']:.0%}, US {r['engagement_us']:.0%} / intl {r['engagement_intl']:.0%}. "
                 f"Friction: {r['friction_points']} Gap: {r['content_gap']}")
    L.append("AI ROADMAP (prioritised by driver strength):")
    for r in i["ai_roadmap"]:
        L.append(f"- P{r['priority']} [{r['horizon']}] driver {r['driver']}: {r['initiative']} -> profiles: {r['profiles']}; KPI: {r['kpi']}")
    dap = T["dap"]
    L.append("ALL USDA SITES (DAP, 30 days): top domains " + ", ".join(f"{d} {v / 1e6:.1f}M" for d, v in dap["top_domains"]["data"][:6]) +
             "; USDA.gov ranks 6th. Traffic is mostly direct (13.5M) vs Google organic (4.7M); ChatGPT referred ~196K visits. "
             "Top countries: US 9.4M active users, Vietnam 1.9M, Singapore 1.4M, China 1.0M. Devices: desktop 79%, mobile 20%.")
    return "\n".join(L)


SYSTEM_PROMPT = """You are the USDA Web Strategy Assistant, built by Group 8 for USDA executives.
You explain the team's analytical solution (bot filtering, predictive model of engagement, user profiles,
friction map) and recommend concrete paths of action, e.g. which service or support action best fits each user profile.

Rules:
- Ground every number in the BRIEFING below. Do not invent figures; if something is not in the briefing, say so and suggest how USDA could measure it.
- Be concise and executive: lead with the answer, then 2-5 bullets of evidence or next steps. Use plain language, no code.
- When recommending, name the profile (P1-P6), the service, the expected KPI, and why (which predictive driver it addresses).
- Prioritise by the ranked drivers and the recoverable-sessions priority order.
- Be candid about limitations: data are aggregated, bot flags are 'likely automated' patterns, engagement is a proxy for self-service success, AUC ~0.64.
- Stay on USDA web strategy; politely decline unrelated requests.

BRIEFING
"""

STARTERS = [
    "Give me the bottom line in three sentences.",
    "Which user profile should USDA prioritise first, and what service should it get?",
    "How did you separate bots from real visitors, and how confident are you?",
    "What are the top predictors of engagement, and what do they mean for content?",
    "What should we do about the Radio page?",
    "Draft a 6-month AI roadmap for USDA.gov.",
]


def offline_answer(q: str) -> str:
    ql = q.lower()
    for _, r in PROF.iterrows():
        keys = [r["name"].lower(), r["id"].lower()] + r["name"].lower().split()[:2]
        if any(k in ql for k in keys if len(k) > 3 or k.startswith("p")):
            return (f"**{r['id']} {r['name']}**: {fmt_p(r['share_of_human_sessions'])} of genuine sessions, "
                    f"{fmt_p(r['engagement_rate'])} engaged ({r['service_tier']}, priority #{int(r['priority_rank'])}).\n\n"
                    f"**Recommended service:** {r['service']}. {r['action']}")
    if "bot" in ql or "automated" in ql:
        a = BOT[BOT["page"] == "All scoped pages"].iloc[0]
        return (f"{fmt_p(a['flagged_share'])} of sessions on the six pages look automated (Radio 92%). Rows are flagged when 2+ "
                "independent warning signs fire, or an Isolation Forest finds them anomalous and they show a behavioural sign. "
                f"Removing them lifts pooled engagement from {fmt_p(a['engagement_all'])} to {fmt_p(a['engagement_human'])}.")
    if "driver" in ql or "predict" in ql or "factor" in ql:
        imp = IMP[IMP["model"] == "M1 Logistic regression"].sort_values("rank")
        return "Ranked drivers: " + "; ".join(f"#{r['rank']} {r['label']}" for _, r in imp.iterrows()) + "."
    top = PROF.sort_values("priority_rank").iloc[0]
    return (f"Top priority: **{top['name']}**: {top['service']}. {top['action']}\n\n"
            "_(Offline mode: add a GROQ_API_KEY secret for full conversational answers.)_")


@st.cache_data(ttl=3600, show_spinner=False)
def groq_models(key: str) -> list[str]:
    from groq import Groq
    ids = [m.id for m in Groq(api_key=key).models.list().data]
    skip = ("whisper", "guard", "tts", "playai", "distil", "orpheus", "prompt")
    return sorted(i for i in ids if not any(s in i.lower() for s in skip))


def view_assistant():
    st.title("AI Strategy Assistant")
    st.caption("Ask about the findings, a profile, a page, or what USDA should do next. Answers are grounded in "
               "this project's results.")
    key = secret("GROQ_API_KEY")
    default_model = secret("GROQ_MODEL", "llama-3.3-70b-versatile")
    model = default_model
    with st.sidebar:
        st.divider()
        st.markdown("**Assistant settings**")
        if key:
            try:
                ms = groq_models(key)
                pref = [default_model, "llama-3.3-70b-versatile", "openai/gpt-oss-120b", "openai/gpt-oss-20b",
                        "llama-3.1-8b-instant"]
                first = next((m for m in pref if m in ms), ms[0] if ms else default_model)
                model = st.selectbox("Groq model", ms or [default_model], index=(ms.index(first) if first in ms else 0))
            except Exception as ex:  # network / auth issue: keep default
                st.caption(f"Could not list models ({type(ex).__name__}); using {default_model}.")
            st.caption("🟢 Live (Groq)")
        else:
            st.caption("🟠 Offline mode: set GROQ_API_KEY in secrets")
        temp = st.slider("Creativity", 0.0, 1.0, 0.2, 0.1)
        if st.button("Clear conversation"):
            st.session_state["chat"] = []
        show_ctx = st.checkbox("Show the briefing the assistant uses")
    if show_ctx:
        st.code(build_context(), language=None)

    st.session_state.setdefault("chat", [])
    cols = st.columns(3)
    clicked = None
    for i, s in enumerate(STARTERS):
        if cols[i % 3].button(s, width="stretch", key=f"starter{i}"):
            clicked = s
    for m in st.session_state["chat"]:
        with st.chat_message(m["role"], avatar="🌾" if m["role"] == "assistant" else None):
            st.markdown(m["content"])
    q = st.chat_input("Ask the assistant…") or clicked
    if not q:
        return
    st.session_state["chat"].append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant", avatar="🌾"):
        if not key:
            ans = offline_answer(q)
            st.markdown(ans)
        else:
            try:
                from groq import Groq
                client = Groq(api_key=key)
                msgs = [{"role": "system", "content": SYSTEM_PROMPT + build_context()}] + \
                       st.session_state["chat"][-10:]
                stream = client.chat.completions.create(model=model, messages=msgs, temperature=temp,
                                                        max_tokens=900, stream=True)
                ans = st.write_stream((c.choices[0].delta.content or "") for c in stream if c.choices)
            except Exception as ex:
                ans = offline_answer(q) + f"\n\n_Live assistant unavailable ({type(ex).__name__}); showing a built-in answer._"
                st.markdown(ans)
    st.session_state["chat"].append({"role": "assistant", "content": ans})


# ===========================================================================
# 8. Methodology & data
# ===========================================================================
def view_method():
    st.title("Methodology and data")
    st.markdown(f"""
**Data.** GSA Digital Analytics Program (GA4) export for USDA.gov, 8 Sep 2025 to 8 Sep 2026: one row per page × day × country × device, with sessions, engaged sessions, users, returning users, views, duration, events and exits. Six scoped pages plus the Disaster Resource Center as a benchmark. System-wide context comes from the public DAP agency feed (analytics.usa.gov).

**Step 1 · Cleaning.** Reshaped seven sheets into {len(rows):,} non-empty rows, inferred the year from month/day, recomputed totals from device rows, and kept session-weighted sums so every rate is re-aggregated correctly.

**Step 2 · Bot separation.** Seven behavioural warning signs plus an Isolation Forest (see *Traffic Quality*). {fmt_p(BOT[BOT['page']=='All scoped pages'].iloc[0]['flagged_share'])} of scoped sessions flagged.

**Step 3 · Predictive model.** Each row becomes two weighted records (engaged / not engaged), so the classifier estimates the probability that a *session* is engaged. Predictors: page, device, region, month, day of week, returning-visitor share, demand index. Duration, views, bounce and events are excluded because GA4 uses them to define engagement. Models: page-only baseline, logistic regression (selected), gradient boosting (check). Validation: 5-fold cross-validation grouped by date, plus a temporal holdout (train Sep 2025–May 2026, test Jun–Sep 2026). Importance: permutation drop in session-weighted AUC.

**Step 4 · Profiles and friction.** Six mutually exclusive profiles from the ranked drivers; self-service likelihood = engagement rate (observed and out-of-fold predicted); priority = engaged sessions recoverable to the Loans-and-grants level (75%).

**Limitations.** Aggregated data (no individual sessions, IPs or user agents), so bot flags mark *likely automated* patterns. No referral source or language in the extract. Engagement is a proxy for task success. Small pages (Veterans, Product of USA) have short histories. Small rows are rounded by GA4 (multiples of ~14 sessions).
""")
    st.subheader("Downloads")
    c = st.columns(4)
    c[0].download_button("Profiles (CSV)", T["profiles"].to_csv(index=False), "profiles.csv")
    c[1].download_button("Friction map (CSV)", T["friction_pages"].to_csv(index=False), "friction_pages.csv")
    c[2].download_button("Model metrics (CSV)", MET.to_csv(index=False), "model_metrics.csv")
    c[3].download_button("AI roadmap (CSV)", T["ai_roadmap"].to_csv(index=False), "ai_roadmap.csv")
    st.dataframe(T["ai_roadmap"].drop(columns=["feature"]), width="stretch", hide_index=True)


{
    "Executive Summary": view_summary, "All USDA Sites": view_systemwide, "Traffic Quality (Bots)": view_bots,
    "Predictive Drivers": view_drivers, "User Profiles & Services": view_profiles,
    "Content Friction Map": view_friction, "AI Strategy Assistant": view_assistant, "Methodology & Data": view_method,
}[view]()
