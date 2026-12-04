"""
Step 5 - Export a compact dataset for the Streamlit app.

The app needs row-level data for its filters but not every analysis column, so we keep
the columns it uses and compress to a gzip CSV (small enough for GitHub and Streamlit
Community Cloud, readable with pandas alone).

Output: data/app/app_rows.csv.gz  plus copies of the small summary tables.
"""
from pathlib import Path
import shutil
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import region_of  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
APP = ROOT / "data" / "app"
APP.mkdir(parents=True, exist_ok=True)


def main():
    f = pd.read_csv(PROC / "usda_flagged.csv")
    m = pd.read_csv(PROC / "model_rows.csv", usecols=["page", "date", "country", "device", "profile", "p_engaged"])
    m["device"] = m["device"]  # already harmonised in model rows
    f["device_group"] = f["device"].replace({"smart tv": "tablet / other", "tablet": "tablet / other"})
    f = f.merge(m.rename(columns={"device": "device_group"}), on=["page", "date", "country", "device_group"], how="left")
    f["region"] = f["country"].map(region_of)
    keep = ["page", "scoped", "date", "year_month", "dow", "country", "region", "is_us", "device_group",
            "sessions", "engaged_sessions", "exits", "views_x_sessions", "duration_x_sessions",
            "returning_users", "total_users", "is_bot", "flag_rules", "flag_anomaly", "n_signals",
            "sig_ultra_short", "sig_no_return", "sig_phantom_views", "sig_crawler_depth",
            "sig_volume_spike", "sig_desktop_monoculture", "sig_instant_exit", "profile", "p_engaged"]
    out = f[keep].rename(columns={"device_group": "device"})
    out.to_csv(APP / "app_rows.csv.gz", index=False, compression="gzip")
    for name in ["bot_summary.csv", "bot_signal_counts.csv", "bot_top_sources.csv", "model_metrics.csv",
                 "feature_importance.csv", "driver_effects.csv", "logit_odds_ratios.csv", "logit_params.json",
                 "profiles.csv", "profile_page_matrix.csv", "friction_pages.csv", "ai_roadmap.csv",
                 "insights.json", "dap_systemwide.json"]:
        shutil.copy(PROC / name, APP / name)
    print(f"app rows: {len(out):,}  ->  {(APP / 'app_rows.csv.gz').stat().st_size / 1e6:.1f} MB")
    assert out.loc[out["scoped"] & ~out["is_bot"], "profile"].notna().all()


if __name__ == "__main__":
    main()
