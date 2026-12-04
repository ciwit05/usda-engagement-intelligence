"""
Step 1 - Clean and reshape the raw GA4 / DAP export.

Input : data/raw/USDA_Dataset_Raw.xlsx  (7 sheets, one per page)
Output: data/processed/usda_clean.csv.gz   (one row per page x date x country x device)

Raw layout per sheet
  rows 0-4  : comment banner ("# USDA Agency", "# 20250908-20260908")
  row 6     : device-category group header (desktop / mobile / tablet / smart tv / Totals)
  row 7     : metric header (Active users ... Exits), repeated per device group
  row 8     : grand-total row (dropped; we recompute totals ourselves)
  rows 9+   : one row per page title x month x day x country
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "USDA_Dataset_Raw.xlsx"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

SHEET_TO_PAGE = {
    "Homepage": "Homepage",
    "Radio Page": "Radio",
    "Press Release Page": "Press releases",
    "Product of USA Page": "Product of USA",
    "Grants and Loans Page": "Loans and grants",
    "Veterans": "Veterans",
    "Disaster Resources Page": "Disaster Resource Center",
}
SCOPED_PAGES = ["Homepage", "Press releases", "Radio", "Product of USA",
                "Loans and grants", "Veterans"]

METRICS = ["active_users", "total_users", "returning_users", "sessions",
           "engaged_sessions", "views_per_session", "avg_session_duration",
           "bounce_rate", "event_count", "exits"]
ID_COLS = ["page_title", "month", "day", "country", "path"]


def infer_date(month: int, day: int) -> pd.Timestamp:
    """The export covers 2025-09-08 .. 2026-09-08 but only gives month and day.
    Sep 8+ through Dec -> 2025; Jan through Sep 7 -> 2026.
    (Sep 8 appears in both years; GA4 merges it, we assign it to 2025.)"""
    year = 2025 if (month > 9 or (month == 9 and day >= 8)) else 2026
    return pd.Timestamp(year=year, month=month, day=day)


def parse_sheet(xl: pd.ExcelFile, sheet: str) -> pd.DataFrame:
    raw = pd.read_excel(xl, sheet, header=None)
    devices = raw.iloc[6].ffill()
    data = raw.iloc[9:].reset_index(drop=True)  # skip banner, headers, grand total
    data = data.dropna(how="all", axis=1)
    ids = data.iloc[:, :5].copy()
    ids.columns = ID_COLS

    frames = []
    ncols = raw.shape[1]
    col = 5
    while col + len(METRICS) <= ncols:
        device = str(devices.iloc[col]).strip().lower()
        if device in ("nan", ""):
            break
        block = raw.iloc[9:, col:col + len(METRICS)].reset_index(drop=True)
        block.columns = METRICS
        if device != "totals":  # keep device-level rows; totals are recomputed
            f = pd.concat([ids, block], axis=1)
            f["device"] = device
            frames.append(f)
        col += len(METRICS)

    df = pd.concat(frames, ignore_index=True)
    df["page"] = SHEET_TO_PAGE[sheet]
    return df


def main():
    if not RAW.exists():
        raise SystemExit(f"Raw workbook not found at {RAW}.\n"
                         "It is kept in the team Google Drive (too large for GitHub's web uploader): "
                         "download USDA_Dataset_Raw.xlsx into data/raw/ and run again.")
    xl = pd.ExcelFile(RAW)
    df = pd.concat([parse_sheet(xl, s) for s in xl.sheet_names], ignore_index=True)

    for c in METRICS + ["month", "day"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["month", "day"])
    df[METRICS] = df[METRICS].fillna(0)
    df["month"] = df["month"].astype(int)
    df["day"] = df["day"].astype(int)

    # Drop empty cells (GA4 exports zero rows for every device x country x day combination)
    df = df[df["sessions"] > 0].copy()

    df["date"] = [infer_date(m, d) for m, d in zip(df["month"], df["day"])]
    df["year_month"] = df["date"].dt.to_period("M").astype(str)
    df["dow"] = df["date"].dt.day_name()
    df["is_weekend"] = df["date"].dt.dayofweek >= 5
    df["country"] = df["country"].fillna("(not set)").astype(str).str.strip()
    df["is_us"] = df["country"].eq("United States")
    df["scoped"] = df["page"].isin(SCOPED_PAGES)

    # Page titles include translated / "Access denied" variants - keep a flag
    df["page_title"] = df["page_title"].astype(str)
    df["title_access_denied"] = df["page_title"].str.contains("Access denied", case=False)

    # Derived session-weighted quantities (so we can re-aggregate correctly)
    df["engagement_rate"] = (df["engaged_sessions"] / df["sessions"]).clip(0, 1)
    df["returning_share"] = (df["returning_users"] / df["total_users"].replace(0, np.nan)).fillna(0).clip(0, 1)
    df["exit_rate"] = (df["exits"] / df["sessions"]).clip(0, 5)
    df["duration_x_sessions"] = df["avg_session_duration"] * df["sessions"]
    df["views_x_sessions"] = df["views_per_session"] * df["sessions"]
    df["bounces"] = df["bounce_rate"] * df["sessions"]
    df["events_per_session"] = df["event_count"] / df["sessions"]

    cols = ["page", "scoped", "page_title", "path", "date", "year_month", "month", "day",
            "dow", "is_weekend", "country", "is_us", "device"] + METRICS + [
            "engagement_rate", "returning_share", "exit_rate", "events_per_session",
            "duration_x_sessions", "views_x_sessions", "bounces", "title_access_denied"]
    df = df[cols].sort_values(["page", "date", "country", "device"]).reset_index(drop=True)
    df.to_csv(OUT / "usda_clean.csv.gz", index=False)

    print(f"rows: {len(df):,}")
    print(df.groupby("page").agg(rows=("sessions", "size"), sessions=("sessions", "sum"),
                                 engaged=("engaged_sessions", "sum"),
                                 start=("date", "min"), end=("date", "max")))


if __name__ == "__main__":
    main()
