"""
Step 5 - Export a compact dataset for the Streamlit app.

The app needs row-level data for its filters but not every analysis column, so we keep
the columns it uses and round values so the file stays small for GitHub's web uploader.

Output: data/app/app_rows_part1.csv ... part5.csv  plus copies of the small summary tables.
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
    f = pd.read_csv(PROC / "usda_flagged.csv.gz")
    f["device_group"] = f["device"].replace({"smart tv": "tablet / other", "tablet": "tablet / other"})
    f["region"] = f["country"].map(region_of)
    keep = ["page", "date", "region", "is_us", "device_group",
            "sessions", "engaged_sessions", "exits", "views_x_sessions", "duration_x_sessions",
            "returning_users", "total_users", "is_bot",
            "sig_ultra_short", "sig_no_return", "sig_phantom_views", "sig_crawler_depth",
            "sig_volume_spike", "sig_desktop_monoculture", "sig_instant_exit"]
    out = f[keep].rename(columns={"device_group": "device"}).copy()
    # compact encoding: booleans as 0/1, weighted sums rounded (month, weekday and scope are derived in the app)
    for c in ["is_us", "is_bot"] + [c for c in out if c.startswith("sig_")]:
        out[c] = out[c].astype(int)
    out[["views_x_sessions", "duration_x_sessions"]] = out[["views_x_sessions", "duration_x_sessions"]].round(1)
    # plain CSV: GitHub's web uploader rejects some compressed files
    # split into ~700 KB parts: GitHub's web uploader rejects larger data files
    for stale in list(APP.glob("app_rows*.csv*")):
        stale.unlink()
    n_parts = 5
    size = -(-len(out) // n_parts)
    for i in range(n_parts):
        out.iloc[i * size:(i + 1) * size].to_csv(APP / f"app_rows_part{i + 1}.csv", index=False)
    for name in ["bot_summary.csv", "bot_signal_counts.csv", "bot_top_sources.csv", "model_metrics.csv",
                 "feature_importance.csv", "driver_effects.csv", "logit_odds_ratios.csv", "logit_params.json",
                 "profiles.csv", "profile_page_matrix.csv", "friction_pages.csv", "ai_roadmap.csv",
                 "insights.json", "dap_systemwide.json"]:
        shutil.copy(PROC / name, APP / name)
    assert len(out) == len(f), "row count changed during export"
    total = sum(p.stat().st_size for p in APP.glob("app_rows_part*.csv"))
    print(f"app rows: {len(out):,}  ->  {n_parts} parts, {total / 1e6:.1f} MB total")


if __name__ == "__main__":
    main()
