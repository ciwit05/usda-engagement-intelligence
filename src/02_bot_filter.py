"""
Step 2 - Separate likely automated (bot) traffic from genuine visitor activity.

The extract is aggregated (page x date x country x device), so we flag *rows* whose
behaviour looks automated, not individual bots. No IP, user-agent or browser data exist.

Two layers
  A. Rule signals (7 warning signs). A row is rule-flagged when 2+ independent signals
     fire. "Under 5 s" and "instant exit" together count once: both describe a quick
     bounce, which one real person can produce.
  B. Isolation Forest anomaly score on behavioural features. A row that is anomalous
     AND shows at least one behavioural warning sign is also flagged.
     (Volume alone is never enough: the Oct-2025 shutdown/SNAP surge of real U.S.
     visitors to the Homepage is kept as human traffic.)

Bounce rate and engagement rate are deliberately NOT used as signals: in GA4 bounce
rate = 1 - engagement rate, so using them would bias the engagement estimates and the
predictive target.

Output: data/processed/usda_flagged.csv.gz  (+ bot_summary.csv, bot_signal_counts.csv)
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"

SIGNALS = {
    "sig_ultra_short": "Average visit under 5 seconds",
    "sig_no_return": "Almost no returning visitors (<1%) on 50+ sessions",
    "sig_phantom_views": "Sessions without page views (<0.5 views per session)",
    "sig_crawler_depth": "Crawler-like depth (>8 views per session or >30 min average)",
    "sig_volume_spike": "Volume spike: >10x the usual daily level for this page/country/device",
    "sig_desktop_monoculture": "Non-U.S. country sending >=97% desktop traffic to the page",
    "sig_instant_exit": "Single-page visits that nearly all exit (exit rate >=95%)",
}


def add_signals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["sig_ultra_short"] = df["avg_session_duration"] < 5
    df["sig_no_return"] = (df["returning_share"] < 0.01) & (df["sessions"] >= 50)
    df["sig_phantom_views"] = df["views_per_session"] < 0.5
    df["sig_crawler_depth"] = (df["views_per_session"] > 8) | (df["avg_session_duration"] > 1800)

    key = ["page", "country", "device"]
    med = df.groupby(key)["sessions"].transform("median")
    df["spike_ratio"] = df["sessions"] / med.clip(lower=1)
    df["sig_volume_spike"] = (df["spike_ratio"] > 10) & (df["sessions"] >= 500)

    cp = df.groupby(["page", "country"]).apply(
        lambda g: pd.Series({
            "cp_sessions": g["sessions"].sum(),
            "cp_desktop_share": g.loc[g["device"] == "desktop", "sessions"].sum() / g["sessions"].sum(),
        }), include_groups=False).reset_index()
    df = df.merge(cp, on=["page", "country"], how="left")
    df["sig_desktop_monoculture"] = (~df["is_us"]) & (df["cp_desktop_share"] >= 0.97) & (df["cp_sessions"] >= 1000)

    df["sig_instant_exit"] = (df["exit_rate"] >= 0.95) & (df["views_per_session"] <= 1.05)

    # "Under 5 s" and "instant exit" both describe one quick bounce, which a real person
    # can produce; they count as ONE piece of evidence, not two.
    quick_bounce = df["sig_ultra_short"] | df["sig_instant_exit"]
    others = ["sig_no_return", "sig_phantom_views", "sig_crawler_depth",
              "sig_volume_spike", "sig_desktop_monoculture"]
    df["n_signals"] = quick_bounce.astype(int) + df[others].sum(axis=1)
    # Behavioural signals describe how visits behave (not how many arrive). A news-driven
    # surge of real visitors trips the volume signal only, so it is never enough alone.
    behav = ["sig_ultra_short", "sig_instant_exit", "sig_no_return",
             "sig_phantom_views", "sig_crawler_depth"]
    df["has_behavioural"] = df[behav].any(axis=1)
    return df


def add_anomaly(df: pd.DataFrame, contamination: float = 0.05, seed: int = 42) -> pd.DataFrame:
    df = df.copy()
    X = pd.DataFrame({
        "log_sessions": np.log1p(df["sessions"]),
        "log_duration": np.log1p(df["avg_session_duration"]),
        "views_per_session": df["views_per_session"].clip(0, 20),
        "returning_share": df["returning_share"],
        "exit_rate": df["exit_rate"].clip(0, 2),
        "log_spike": np.log1p(df["spike_ratio"]),
        "desktop_share_country": df["cp_desktop_share"],
        "sessions_per_user": (df["sessions"] / df["total_users"].replace(0, np.nan)).fillna(1).clip(0, 10),
    })
    iso = IsolationForest(n_estimators=300, contamination=contamination, random_state=seed)
    iso.fit(X)
    df["anomaly_score"] = -iso.score_samples(X)  # higher = more anomalous
    df["is_anomaly"] = iso.predict(X) == -1
    return df


def main():
    df = pd.read_csv(PROC / "usda_clean.csv.gz", parse_dates=["date"])
    df = add_signals(df)
    df = add_anomaly(df)

    df["flag_rules"] = df["n_signals"] >= 2
    df["flag_anomaly"] = df["is_anomaly"] & df["has_behavioural"]
    df["is_bot"] = df["flag_rules"] | df["flag_anomaly"]
    df["traffic_class"] = np.where(df["is_bot"], "Likely automated", "Likely human")
    df.to_csv(PROC / "usda_flagged.csv.gz", index=False)

    # Page-level summary: share flagged and engagement before / after
    def summ(g):
        h = g[~g["is_bot"]]
        return pd.Series({
            "sessions_all": g["sessions"].sum(),
            "sessions_human": h["sessions"].sum(),
            "flagged_share": 1 - h["sessions"].sum() / g["sessions"].sum(),
            "engagement_all": g["engaged_sessions"].sum() / g["sessions"].sum(),
            "engagement_human": h["engaged_sessions"].sum() / max(h["sessions"].sum(), 1),
            "flag_by_rules_share": g.loc[g["flag_rules"], "sessions"].sum() / g["sessions"].sum(),
        })
    summary = df.groupby("page").apply(summ, include_groups=False)
    summary.loc["All scoped pages"] = summ(df[df["scoped"]])
    summary["engagement_change_pts"] = 100 * (summary["engagement_human"] - summary["engagement_all"])
    summary.to_csv(PROC / "bot_summary.csv")

    sig = pd.DataFrame({
        "signal": list(SIGNALS.values()),
        "rows_firing": [int(df[s].sum()) for s in SIGNALS],
        "sessions_firing": [int(df.loc[df[s], "sessions"].sum()) for s in SIGNALS],
        "sessions_firing_in_flagged": [int(df.loc[df[s] & df["is_bot"], "sessions"].sum()) for s in SIGNALS],
    })
    sig.to_csv(PROC / "bot_signal_counts.csv", index=False)

    top_bot = (df[df["is_bot"]].groupby(["page", "country"])["sessions"].sum()
               .sort_values(ascending=False).head(15))
    top_bot.reset_index().to_csv(PROC / "bot_top_sources.csv", index=False)

    pd.set_option("display.width", 200)
    print(summary.round(3))
    print(sig)
    print(top_bot)
    print("rows flagged:", int(df["is_bot"].sum()), "of", len(df))


if __name__ == "__main__":
    main()
