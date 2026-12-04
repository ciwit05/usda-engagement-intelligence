"""
Step 4 - Turn predictive drivers into user profiles, a content friction map and an AI roadmap.

Profiles are defined by the ranked drivers from step 3, in order of strength:
  page visited (intent) -> visitor region (U.S. vs international) -> device -> familiarity
They are mutually exclusive and cover all genuine (human) sessions on the six scoped pages.

Likelihood of successful self-service = engaged-session rate, observed and as predicted
out-of-fold by the selected logistic model.

Priority = engaged sessions recoverable if the profile reached the Loans-and-grants level
(75%, the best-performing scoped page): sessions x max(0, 0.75 - engagement rate).

Outputs: profiles.csv, profile_page_matrix.csv, friction_pages.csv, ai_roadmap.csv, insights.json
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
TARGET = 0.75

PROFILES = [
    {
        "id": "P1", "name": "Program & Benefit Seekers",
        "rule": "U.S. or territory visitors on Loans and grants, Veterans or Product of USA",
        "who": "Farmers, ranchers, veterans and producers looking for a specific program, eligibility rule or label standard.",
        "service": "AI eligibility and program finder",
        "action": ("Add a guided 'Which program fits me?' assistant on Loans and grants and Veterans that asks 3-4 questions "
                   "and links straight to the matching program and application checklist. Close the mobile gap "
                   "(mobile engages about 11 points below desktop on Loans and grants) with a mobile-first checklist."),
        "ai_fit": "High: questions are structured and answerable from program rules.",
    },
    {
        "id": "P2", "name": "U.S. Desktop Homepage Regulars",
        "rule": "U.S. visitors on the Homepage using a desktop",
        "who": "Returning desktop users, often professionals and partners, who know the site and navigate on from the Homepage.",
        "service": "Personalised top-task launcher",
        "action": ("Keep the Homepage navigation stable for this group and add a 'Top tasks' strip driven by search "
                   "and click data, so returning users reach programs in one click."),
        "ai_fit": "Medium: benefits from smarter search more than from a chatbot.",
    },
    {
        "id": "P3", "name": "Press & Policy Followers",
        "rule": "U.S. visitors on the Press releases page",
        "who": "Journalists, stakeholders and policy watchers following USDA announcements; strong returning core.",
        "service": "AI news summaries and topic alerts",
        "action": ("Add one-line AI summaries and topic filters to the release list, and a prominent GovDelivery topic "
                   "sign-up. First-time visitors engage at roughly half the rate of returning ones here, so orient "
                   "newcomers to what a release covers before they leave."),
        "ai_fit": "Medium-high: summarisation and topic tagging are low-risk AI uses.",
    },
    {
        "id": "P4", "name": "International Information Seekers",
        "rule": "Visitors outside the U.S. and territories on any non-Radio page",
        "who": "Trade partners, importers, researchers and foreign media, mostly first-time, landing on the Homepage.",
        "service": "Multilingual assistant with trade routing",
        "action": ("Offer machine translation and a multilingual assistant that routes trade, export and standards "
                   "questions to the Foreign Agricultural Service and other agency sites rather than the U.S. "
                   "program pages."),
        "ai_fit": "High: translation and routing scale without staff.",
    },
    {
        "id": "P5", "name": "U.S. Mobile Homepage Newcomers",
        "rule": "U.S. visitors on the Homepage using a phone or tablet",
        "who": "Mostly first-time public visitors on phones, often arriving in waves during news events (e.g. the Oct-2025 shutdown and SNAP benefits news).",
        "service": "Mobile AI answer box with event-driven top tasks",
        "action": ("Put a conversational search / answer box at the top of the mobile Homepage and a rapid-response "
                   "'top questions' banner that the web team can switch on during events (SNAP, shutdown, disasters), "
                   "linking to the answering agency page (e.g. FNS). This is the largest recoverable group."),
        "ai_fit": "Very high: high volume, repetitive questions, low familiarity with USDA's structure.",
    },
    {
        "id": "P6", "name": "Radio Audience",
        "rule": "Genuine visitors on the Radio page",
        "who": "A small human audience for USDA Radio content, hidden inside heavy automated traffic.",
        "service": "Consolidate content and protect from bots",
        "action": ("Add transcripts and topic tags to radio items, cross-link them from related news, and deploy bot "
                   "management on this page; 92% of its sessions look automated. Do not prioritise chatbot "
                   "investment here."),
        "ai_fit": "Low: fix content and traffic quality first.",
    },
]


def assign_profile(d: pd.DataFrame) -> pd.Series:
    us = d["region"].isin(["United States", "U.S. territories"])
    mob = d["device"] != "desktop"
    cond = [
        d["page"].eq("Radio"),
        d["page"].isin(["Loans and grants", "Veterans", "Product of USA"]) & us,
        ~us,
        d["page"].eq("Press releases") & us,
        d["page"].eq("Homepage") & us & mob,
        d["page"].eq("Homepage") & us & ~mob,
    ]
    names = ["Radio Audience", "Program & Benefit Seekers", "International Information Seekers",
             "Press & Policy Followers", "U.S. Mobile Homepage Newcomers", "U.S. Desktop Homepage Regulars"]
    return pd.Series(np.select(cond, names, "Unassigned"), index=d.index)


def metrics(g: pd.DataFrame, p_col="p_engaged_oof") -> pd.Series:
    s = g["sessions"].sum()
    new = g[g["returning_share"] < 0.25]
    ret = g[g["returning_share"] >= 0.25]
    rate = lambda x: x["engaged_sessions"].sum() / x["sessions"].sum() if x["sessions"].sum() else np.nan
    out = {
        "sessions": s,
        "engagement_rate": rate(g),
        "exit_rate": g["exits"].sum() / s,
        "views_per_session": g["views_x_sessions"].sum() / s,
        "avg_duration_s": g["duration_x_sessions"].sum() / s,
        "returning_share": g["returning_users"].sum() / g["total_users"].sum(),
        "mobile_share": g.loc[g["device"] != "desktop", "sessions"].sum() / s,
        "us_share": g.loc[g["region"].isin(["United States", "U.S. territories"]), "sessions"].sum() / s,
        "engagement_new_heavy_days": rate(new),
        "engagement_returning_heavy_days": rate(ret),
    }
    if p_col in g:
        out["predicted_engagement"] = np.average(g[p_col], weights=g["sessions"])
    return pd.Series(out)


def tier(rate: float) -> str:
    if rate >= 0.65:
        return "Well served"
    if rate >= 0.50:
        return "Partially served"
    return "Underserved"


def main():
    d = pd.read_csv(PROC / "model_rows.csv.gz", parse_dates=["date"])
    d["profile"] = assign_profile(d)
    assert (d["profile"] != "Unassigned").all()
    d.to_csv(PROC / "model_rows.csv.gz", index=False)

    total = d["sessions"].sum()
    prof = d.groupby("profile").apply(metrics, include_groups=False)
    prof["share_of_human_sessions"] = prof["sessions"] / total
    prof["service_tier"] = prof["engagement_rate"].map(tier)
    prof["recoverable_engaged_sessions"] = prof["sessions"] * (TARGET - prof["engagement_rate"]).clip(lower=0)
    prof["priority_rank"] = prof["recoverable_engaged_sessions"].rank(ascending=False, method="first").astype(int)
    top_pages = d.groupby(["profile", "page"])["sessions"].sum().reset_index()
    top_pages["share"] = top_pages["sessions"] / top_pages.groupby("profile")["sessions"].transform("sum")
    prof["main_pages"] = top_pages.sort_values("share", ascending=False).groupby("profile").apply(
        lambda g: ", ".join(f"{p} {s:.0%}" for p, s in zip(g["page"].head(3), g["share"].head(3))),
        include_groups=False)
    # October 2025 (shutdown / SNAP news) for the mobile newcomer profile
    oct_ = d[(d["year_month"] == "2025-10")]
    prof["engagement_oct_2025"] = oct_.groupby("profile").apply(
        lambda g: g["engaged_sessions"].sum() / g["sessions"].sum(), include_groups=False)

    meta = pd.DataFrame(PROFILES).set_index("name")
    prof = meta.join(prof).reset_index().rename(columns={"index": "name"})
    prof = prof.sort_values("id")
    prof.to_csv(PROC / "profiles.csv", index=False)

    # Profile x page engagement matrix
    mat = d.groupby(["profile", "page"]).apply(
        lambda g: pd.Series({"sessions": g["sessions"].sum(),
                             "engagement_rate": g["engaged_sessions"].sum() / g["sessions"].sum(),
                             "exit_rate": g["exits"].sum() / g["sessions"].sum()}),
        include_groups=False).reset_index()
    mat.to_csv(PROC / "profile_page_matrix.csv", index=False)

    # Page-level friction map (human traffic, scoped pages + benchmark)
    f = pd.read_csv(PROC / "usda_flagged.csv.gz", parse_dates=["date"])
    f = f[~f["is_bot"]].copy()
    from common import region_of  # noqa: E402
    f["region"] = f["country"].map(region_of)
    pages = f.groupby("page").apply(metrics, include_groups=False)
    r = lambda x: x["engaged_sessions"].sum() / x["sessions"].sum() if x["sessions"].sum() else np.nan
    pages["engagement_desktop"] = f.groupby("page").apply(lambda g: r(g[g["device"] == "desktop"]), include_groups=False)
    pages["engagement_mobile"] = f.groupby("page").apply(lambda g: r(g[g["device"] != "desktop"]), include_groups=False)
    pages["engagement_us"] = f.groupby("page").apply(lambda g: r(g[g["is_us"]]), include_groups=False)
    pages["engagement_intl"] = f.groupby("page").apply(lambda g: r(g[~g["is_us"]]), include_groups=False)
    bench = pages.loc["Disaster Resource Center", "engagement_rate"]
    pages["gap_vs_benchmark_pts"] = 100 * (pages["engagement_rate"] - bench)
    bots = pd.read_csv(PROC / "bot_summary.csv", index_col=0)
    pages["automated_share"] = bots["flagged_share"]

    gaps = {
        "Homepage": ("Mobile visitors engage about 11 points below desktop and 8 in 10 mobile sessions exit from the Homepage. "
                     "During news events (Oct 2025) first-time mobile visitors arrived by the million and engagement fell to 46%.",
                     "No event-driven 'top questions' module; the mobile Homepage does not surface the task people came for (e.g. SNAP status)."),
        "Press releases": ("First-time visitors engage at about half the rate of returning ones; desktop trails mobile. "
                           "Highest pages per session of any page, a sign of list-scanning.",
                           "No summaries, topic filters or 'what changed' context on the release list; a quarter of traffic is automated scraping."),
        "Radio": ("Only 29% of genuine sessions engage and 82% exit. 92% of all Radio sessions look automated.",
                  "Audio-only items without transcripts or links to related news; page is a magnet for automated traffic."),
        "Product of USA": ("Mobile engagement 44% vs desktop 59%; 82% exit rate, the highest of the scoped pages.",
                           "Label-rule content is not answerable at a glance; no FAQ or 'does my product qualify?' tool."),
        "Loans and grants": ("Best-performing scoped page (75%), but mobile trails desktop by 11 points and the few international visitors engage at only 59%.",
                             "Application checklists are desktop-oriented; no guided program finder."),
        "Veterans": ("Three-quarters of visits are mobile; mobile engages 7 points below desktop and 3 in 4 sessions exit.",
                     "Very short history (from Jun 2026) and few sessions; little cross-linking to specific veteran programs."),
        "Disaster Resource Center": ("Benchmark: 81% engagement with mobile out-performing desktop.",
                                     "Model to copy: task-first layout, short page, clear next step."),
    }
    pages["friction_points"] = [gaps.get(p, ("", ""))[0] for p in pages.index]
    pages["content_gap"] = [gaps.get(p, ("", ""))[1] for p in pages.index]
    pages = pages.reset_index()
    pages.to_csv(PROC / "friction_pages.csv", index=False)

    # AI roadmap prioritised by predictive-factor strength
    imp = pd.read_csv(PROC / "feature_importance.csv")
    imp = imp[imp["model"] == "M1 Logistic regression"].set_index("feature")
    road = pd.DataFrame([
        {"priority": 1, "driver": "Page visited (intent)", "feature": "page", "horizon": "0-3 months",
         "initiative": "Mobile AI answer box and event 'top questions' module on the Homepage",
         "profiles": "U.S. Mobile Homepage Newcomers; International Information Seekers",
         "kpi": "Mobile Homepage engagement from 53% to 65%; exit rate below 70%"},
        {"priority": 2, "driver": "Returning-visitor share (familiarity)", "feature": "returning_share", "horizon": "0-3 months",
         "initiative": "First-visit orientation: 'What are you looking for?' guided entry and AI summaries for newcomers",
         "profiles": "U.S. Mobile Homepage Newcomers; Press & Policy Followers",
         "kpi": "Close half of the new vs returning engagement gap"},
        {"priority": 3, "driver": "Visitor region", "feature": "region", "horizon": "3-6 months",
         "initiative": "Multilingual assistant with routing to FAS and agency sites for trade and export questions",
         "profiles": "International Information Seekers",
         "kpi": "International engagement from 56% to 65%"},
        {"priority": 4, "driver": "Device", "feature": "device", "horizon": "3-6 months",
         "initiative": "Mobile-first program finder and application checklists (Loans and grants, Veterans, Product of USA)",
         "profiles": "Program & Benefit Seekers",
         "kpi": "Mobile engagement on program pages within 5 points of desktop"},
        {"priority": 5, "driver": "Day of week", "feature": "dow", "horizon": "6-12 months",
         "initiative": "Use the assistant to cover weekends and evenings when staff help lines are closed",
         "profiles": "All profiles",
         "kpi": "Weekend gap halved (model-adjusted, Saturday runs about 7 points below Mon-Wed)"},
        {"priority": "Enabler", "driver": "Traffic quality (bot share)", "feature": None, "horizon": "0-3 months",
         "initiative": "Bot management on Radio and Press releases, and filtered 'human-only' views in DAP reporting",
         "profiles": "Radio Audience; Press & Policy Followers",
         "kpi": "Automated share on Radio below 25%; reporting shows human-only engagement"},
    ])
    road["driver_auc_drop"] = road["feature"].map(imp["mean"])
    road["driver_rank"] = road["feature"].map(imp["rank"])
    road.to_csv(PROC / "ai_roadmap.csv", index=False)

    # Compact insights file (grounding for the chatbot and the app headline numbers)
    met = pd.read_csv(PROC / "model_metrics.csv")
    eff = pd.read_csv(PROC / "driver_effects.csv")
    sig = pd.read_csv(PROC / "bot_signal_counts.csv")
    topbot = pd.read_csv(PROC / "bot_top_sources.csv")
    raw = pd.read_csv(PROC / "usda_flagged.csv.gz")
    scoped = raw[raw["scoped"]]
    insights = {
        "data": {
            "source": "GSA Digital Analytics Program (GA4) export for USDA.gov, 8 Sep 2025 - 8 Sep 2026",
            "grain": "page x day x country x device (aggregated, not individual sessions)",
            "scoped_sessions_all": int(scoped["sessions"].sum()),
            "scoped_sessions_human": int(scoped.loc[~scoped["is_bot"], "sessions"].sum()),
            "pages": ["Homepage", "Press releases", "Radio", "Product of USA", "Loans and grants", "Veterans"],
            "benchmark": "Disaster Resource Center",
        },
        "bot_filtering": {
            "method": "7 behavioural warning signs; rows flagged when 2+ independent signs fire, or when an Isolation Forest marks the row anomalous and it shows a behavioural sign. Volume alone never flags a row.",
            "by_page": bots.round(4).reset_index().rename(columns={"index": "page"}).to_dict("records"),
            "signals": sig.to_dict("records"),
            "top_automated_sources": topbot.head(10).to_dict("records"),
        },
        "model": {
            "target": "GA4 engaged session (proxy for effective self-service)",
            "selected": "M1 Logistic regression",
            "metrics": met.round(4).to_dict("records"),
            "ranked_drivers": imp.reset_index()[["rank", "label", "mean"]].rename(columns={"mean": "auc_drop"}).sort_values("rank").round(4).to_dict("records"),
            "driver_effects": eff.round(3).to_dict("records"),
            "excluded_for_leakage": ["duration", "views per session", "bounce rate", "event count"],
            "limitation": "No referral source, language, or individual-session data in the extract; AUC around 0.64 reflects aggregated features.",
        },
        "profiles": prof[["id", "name", "rule", "who", "service", "action", "ai_fit", "sessions", "share_of_human_sessions",
                          "engagement_rate", "predicted_engagement", "exit_rate", "returning_share", "mobile_share",
                          "engagement_new_heavy_days", "engagement_returning_heavy_days", "engagement_oct_2025",
                          "service_tier", "recoverable_engaged_sessions", "priority_rank", "main_pages"]].round(4).to_dict("records"),
        "friction_pages": pages[["page", "sessions", "engagement_rate", "exit_rate", "views_per_session", "engagement_desktop",
                                 "engagement_mobile", "engagement_us", "engagement_intl", "gap_vs_benchmark_pts",
                                 "automated_share", "friction_points", "content_gap"]].round(4).to_dict("records"),
        "ai_roadmap": road.drop(columns=["feature"]).round(4).to_dict("records"),
    }
    with open(PROC / "insights.json", "w") as fh:
        json.dump(insights, fh, indent=2, default=float)

    pd.set_option("display.width", 220)
    print(prof[["id", "name", "sessions", "share_of_human_sessions", "engagement_rate", "predicted_engagement",
                "service_tier", "recoverable_engaged_sessions", "priority_rank", "engagement_oct_2025"]].round(3))


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
