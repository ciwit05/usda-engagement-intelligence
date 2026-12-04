"""
Step 3 - Predict engagement on genuine (human) traffic and rank its drivers.

Unit of analysis
  The extract is aggregated (page x date x country x device), but each row carries
  `sessions` and `engaged_sessions`. We expand every row into two weighted records
  (engaged = 1 with weight = engaged sessions; engaged = 0 with weight = the rest), so a
  standard classifier estimates the probability that a *session* is engaged.

Target
  GA4 engaged session (lasted >10 s, or had a key event, or had 2+ page views). This is
  our proxy for effective self-service: the visitor stayed and interacted.

Leakage guard
  Duration, views per session, bounce rate and event count are excluded: GA4 uses them
  (or their inverse) to define an engaged session.

Candidate predictors
  page, device, visitor region, month, day of week, returning-visitor share,
  demand index (how busy the page is that day vs its normal level).
  Referral source is not in the extract (limitation).

Models
  M0 page-only logistic regression (the bar to beat)
  M1 logistic regression, all predictors (interpretable)
  M2 histogram gradient boosting, all predictors (checks for non-linear gains)
  Selected model: M1. It is the most accurate and best calibrated in grouped CV and the
  most stable across folds; M2 does not beat it consistently, so relationships are
  mostly additive and the interpretable model loses nothing.

Validation
  (a) 5-fold cross-validation grouped by date (no day appears in both train and test)
  (b) temporal holdout: train Sep 2025 - May 2026, test Jun - Sep 2026
  Metrics are session-weighted: ROC AUC, log loss, Brier score.
"""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import SCOPED_PAGES, region_of  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
SEED = 42

CAT = ["page", "device", "region", "month_name", "dow"]
NUM = ["returning_share", "demand_index"]
FEATURES = CAT + NUM
LABELS = {
    "page": "Page visited", "device": "Device", "region": "Visitor region",
    "month_name": "Month", "dow": "Day of week",
    "returning_share": "Returning-visitor share", "demand_index": "Demand surge (page busier than usual)",
}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def build_frame() -> pd.DataFrame:
    df = pd.read_csv(PROC / "usda_flagged.csv.gz", parse_dates=["date"])
    df = df[df["scoped"] & ~df["is_bot"]].copy()
    df["device"] = df["device"].replace({"smart tv": "tablet"}).replace({"tablet": "tablet / other"})
    df["region"] = df["country"].map(region_of)
    df["month_name"] = df["month"].map(lambda m: MONTHS[m - 1])
    # demand index: log of page-day human sessions vs the page's median day
    pd_day = df.groupby(["page", "date"])["sessions"].sum().rename("page_day_sessions").reset_index()
    pd_day["page_median"] = pd_day.groupby("page")["page_day_sessions"].transform("median")
    pd_day["demand_index"] = np.log(pd_day["page_day_sessions"] / pd_day["page_median"])
    df = df.merge(pd_day[["page", "date", "demand_index"]], on=["page", "date"])
    df["not_engaged"] = (df["sessions"] - df["engaged_sessions"]).clip(lower=0)
    return df.reset_index(drop=True)


def expand(df: pd.DataFrame):
    """Row -> two weighted binary records."""
    pos = df[FEATURES].assign(y=1, w=df["engaged_sessions"].values, row=df.index)
    neg = df[FEATURES].assign(y=0, w=df["not_engaged"].values, row=df.index)
    out = pd.concat([pos, neg], ignore_index=True)
    out = out[out["w"] > 0]
    # normalise weights to mean 1 so regularisation strength does not depend on traffic volume
    w = out["w"].values / out["w"].values.mean()
    return out[FEATURES], out["y"].values, w, out["row"].values


def make_model(kind: str):
    if kind == "M0 Page-only baseline":
        pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), ["page"])])
        return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000))])
    if kind == "M1 Logistic regression":
        pre = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore", drop=None), CAT),
            ("num", StandardScaler(), NUM)])
        return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=3000, C=1.0))])
    if kind == "M2 Gradient boosting":
        pre = ColumnTransformer([
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT),
            ("num", "passthrough", NUM)])
        clf = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40,
            l2_regularization=1.0, categorical_features=list(range(len(CAT))), random_state=SEED)
        return Pipeline([("pre", pre), ("clf", clf)])
    raise ValueError(kind)


MODELS = ["M0 Page-only baseline", "M1 Logistic regression", "M2 Gradient boosting"]


def scores(y, p, w):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {"auc": roc_auc_score(y, p, sample_weight=w),
            "log_loss": log_loss(y, p, sample_weight=w),
            "brier": brier_score_loss(y, p, sample_weight=w)}


def permutation_importance(model, df_test, n_repeats=3, rng=None):
    """Drop in session-weighted AUC when one predictor is shuffled across rows."""
    X, y, w, _ = expand(df_test)
    base = roc_auc_score(y, model.predict_proba(X)[:, 1], sample_weight=w)
    out = {}
    for f in FEATURES:
        drops = []
        for _ in range(n_repeats):
            d2 = df_test.copy()
            d2[f] = rng.permutation(d2[f].values)
            X2, y2, w2, _ = expand(d2)
            drops.append(base - roc_auc_score(y2, model.predict_proba(X2)[:, 1], sample_weight=w2))
        out[f] = float(np.mean(drops))
    return out


def main():
    rng = np.random.default_rng(SEED)
    df = build_frame()
    print(f"human rows: {len(df):,}  sessions: {df['sessions'].sum():,.0f}")

    metrics, imp_rows = [], []
    oof = {m: np.zeros(len(df)) for m in MODELS}

    # (a) grouped CV by date
    gkf = GroupKFold(n_splits=5)
    for fold, (tr, te) in enumerate(gkf.split(df, groups=df["date"])):
        dtr, dte = df.iloc[tr], df.iloc[te]
        Xtr, ytr, wtr, _ = expand(dtr)
        Xte, yte, wte, rte = expand(dte)
        for m in MODELS:
            model = make_model(m).fit(Xtr, ytr, clf__sample_weight=wtr)
            p = model.predict_proba(Xte)[:, 1]
            metrics.append({"validation": "5-fold CV grouped by date", "fold": fold, "model": m, **scores(yte, p, wte)})
            # out-of-fold row-level predicted engagement
            prow = model.predict_proba(dte[FEATURES])[:, 1]
            oof[m][te] = prow
            if m != "M0 Page-only baseline":
                imp = permutation_importance(model, dte, n_repeats=2, rng=rng)
                for f, v in imp.items():
                    imp_rows.append({"model": m, "fold": fold, "feature": f, "auc_drop": v})
        print("fold", fold, "done")

    # (b) temporal holdout
    cut = pd.Timestamp("2026-06-01")
    dtr, dte = df[df["date"] < cut], df[df["date"] >= cut]
    Xtr, ytr, wtr, _ = expand(dtr)
    Xte, yte, wte, _ = expand(dte)
    for m in MODELS:
        model = make_model(m).fit(Xtr, ytr, clf__sample_weight=wtr)
        p = model.predict_proba(Xte)[:, 1]
        metrics.append({"validation": "Temporal holdout (Jun-Sep 2026)", "fold": 0, "model": m, **scores(yte, p, wte)})

    met = pd.DataFrame(metrics)
    met_sum = met.groupby(["validation", "model"])[["auc", "log_loss", "brier"]].agg(["mean", "std"])
    met_sum.columns = [f"{a}_{b}" for a, b in met_sum.columns]
    met_sum = met_sum.reset_index()
    base = met_sum[met_sum["model"] == "M0 Page-only baseline"].set_index("validation")["auc_mean"]
    met_sum["auc_lift_vs_page_only"] = met_sum["auc_mean"] - met_sum["validation"].map(base)
    met_sum.to_csv(PROC / "model_metrics.csv", index=False)

    imp = pd.DataFrame(imp_rows).groupby(["model", "feature"])["auc_drop"].agg(["mean", "std"]).reset_index()
    imp["label"] = imp["feature"].map(LABELS)
    imp["rank"] = imp.groupby("model")["mean"].rank(ascending=False).astype(int)
    imp = imp.sort_values(["model", "rank"])
    imp.to_csv(PROC / "feature_importance.csv", index=False)

    # Final models on all human data
    X, y, w, _ = expand(df)
    final = {m: make_model(m).fit(X, y, clf__sample_weight=w) for m in MODELS}

    # Logistic odds ratios (interpretable direction)
    lr = final["M1 Logistic regression"]
    names = lr.named_steps["pre"].get_feature_names_out()
    coefs = lr.named_steps["clf"].coef_[0]
    odds = pd.DataFrame({"term": names, "coef": coefs, "odds_ratio": np.exp(coefs)})
    odds["term"] = odds["term"].str.replace("cat__", "").str.replace("num__", "")
    odds.to_csv(PROC / "logit_odds_ratios.csv", index=False)

    # Portable parameters so the app can score scenarios without pickled sklearn objects
    enc = lr.named_steps["pre"].named_transformers_["cat"]
    sc = lr.named_steps["pre"].named_transformers_["num"]
    k = sum(len(c) for c in enc.categories_)
    params = {
        "intercept": float(lr.named_steps["clf"].intercept_[0]),
        "categorical": {f: {str(lvl): float(c) for lvl, c in zip(cats, coefs[i0:i0 + len(cats)])}
                        for f, cats, i0 in zip(CAT, enc.categories_,
                                               np.cumsum([0] + [len(c) for c in enc.categories_[:-1]]))},
        "numeric": {f: {"coef": float(coefs[k + j]), "mean": float(sc.mean_[j]), "scale": float(sc.scale_[j])}
                    for j, f in enumerate(NUM)},
    }
    with open(PROC / "logit_params.json", "w") as fh:
        json.dump(params, fh, indent=2)
    # self-check: portable scoring reproduces sklearn
    z = params["intercept"] + sum(df[f].astype(str).map(params["categorical"][f]).values for f in CAT)
    z = z + sum(params["numeric"][f]["coef"] * (df[f] - params["numeric"][f]["mean"]) / params["numeric"][f]["scale"] for f in NUM)
    assert np.allclose(1 / (1 + np.exp(-z)), lr.predict_proba(df[FEATURES])[:, 1], atol=1e-6)

    # Level effects from the selected logistic model: average predicted engagement when every
    # session is set to that level (session-weighted), i.e. a partial-dependence effect that
    # holds the other predictors at their observed mix.
    gb = final["M1 Logistic regression"]
    eff = []
    wts = df["sessions"].values
    for f in CAT:
        for lvl in sorted(df[f].unique()):
            d2 = df[FEATURES].copy()
            d2[f] = lvl
            p = gb.predict_proba(d2)[:, 1]
            eff.append({"feature": f, "label": LABELS[f], "level": lvl,
                        "pred_engagement": float(np.average(p, weights=wts)),
                        "observed_engagement": float(df.loc[df[f] == lvl, "engaged_sessions"].sum() /
                                                     df.loc[df[f] == lvl, "sessions"].sum()),
                        "sessions": float(df.loc[df[f] == lvl, "sessions"].sum())})
    for f, grid in [("returning_share", [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]),
                    ("demand_index", [-1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0])]:
        for v in grid:
            d2 = df[FEATURES].copy()
            d2[f] = v
            p = gb.predict_proba(d2)[:, 1]
            eff.append({"feature": f, "label": LABELS[f], "level": v,
                        "pred_engagement": float(np.average(p, weights=wts)),
                        "observed_engagement": np.nan, "sessions": np.nan})
    pd.DataFrame(eff).to_csv(PROC / "driver_effects.csv", index=False)

    # Row-level predictions for profiles / friction (out-of-fold for honesty, plus full-fit)
    df["p_engaged_oof"] = oof["M1 Logistic regression"]
    df["p_engaged"] = gb.predict_proba(df[FEATURES])[:, 1]
    df.to_csv(PROC / "model_rows.csv.gz", index=False)

    pd.set_option("display.width", 200)
    print(met_sum.round(4))
    print(imp[["model", "rank", "label", "mean", "std"]].round(4))
    with open(PROC / "model_meta.json", "w") as fh:
        json.dump({"features": FEATURES, "labels": LABELS, "n_rows": int(len(df)),
                   "n_sessions": float(df["sessions"].sum()),
                   "temporal_cut": str(cut.date())}, fh, indent=2)


if __name__ == "__main__":
    main()
