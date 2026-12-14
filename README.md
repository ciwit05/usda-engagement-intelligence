# USDA Web Engagement Intelligence: Group 8 Final Project

Team: Vraj Shah · Ashish Mallur Jr. · Grant Weingaertner · Audrey Gardner · Cole Witmer

A two-layer assessment of USDA web usage, built for USDA executives:

1. **System-wide descriptive analysis** of all USDA websites (GSA Digital Analytics Program feed) and 12-month trends for USDA.gov.
2. **Predictive analysis** of what drives engagement and effective self-service on six USDA.gov pages (Homepage, Press releases, Radio, Product of USA, Loans and grants, Veterans), after separating genuine visitors from bot traffic. The drivers become user profiles, a content friction map and an AI roadmap.

The results are delivered as an interactive **Streamlit app** with an **AI Strategy Assistant** (Groq LLM) grounded in the findings.

---

## Deployed app

| | |
|---|---|
| **URL** | https://usda-engagement-intelligence.streamlit.app |
| **Credentials** | None required |

---

## Key results

| | |
|---|---|
| Sessions on the six scoped pages (8 Sep 2025 – 8 Sep 2026) | **15.2M** |
| Flagged as likely automated | **55%** (Radio 92%, Press releases 25%, Homepage 4.5%) |
| Pooled engagement, raw → genuine visitors | **38% → 56%** |
| Selected model | Logistic regression, AUC **0.640** (5-fold CV by date), **+0.069** over a page-only model; **0.634** on unseen months |
| Ranked drivers | 1. Page visited · 2. Returning-visitor share · 3. Visitor region · 4. Device · 5. Day of week · 6. Month · 7. Demand surge (none) |
| Top-priority profile | **U.S. Mobile Homepage Newcomers**: 35% of genuine sessions, 52% engaged (46% during the Oct-2025 shutdown/SNAP surge) |

### User profiles

| ID | Profile | Share of genuine sessions | Engaged | Tier | Priority | Recommended service |
|---|---|---|---|---|---|---|
| P1 | Program & Benefit Seekers | 6% | 74% | Well served | 6 | AI eligibility and program finder |
| P2 | U.S. Desktop Homepage Regulars | 35% | 65% | Partially served | 3 | Personalised top-task launcher |
| P3 | Press & Policy Followers | 4% | 59% | Partially served | 5 | AI news summaries and topic alerts |
| P4 | International Information Seekers | 10% | 56% | Partially served | 4 | Multilingual assistant with trade routing |
| P5 | U.S. Mobile Homepage Newcomers | 35% | 52% | Partially served | **1** | Mobile AI answer box with event-driven top tasks |
| P6 | Radio Audience | 10% | 29% | Underserved | 2 | Consolidate content and protect from bots |

Priority = engaged sessions recoverable if the profile reached the Loans-and-grants level (75%).

---

## Repository layout

```
app.py                       Streamlit app (9 tabs incl. AI assistant; sidebar filters)
requirements.txt
run_pipeline.sh              rebuilds every dataset from the raw workbook (~30 s)
.streamlit/
  config.toml                theme
  secrets.toml.example       template for GROQ_API_KEY / GROQ_MODEL / APP_PASSWORD
src/
  common.py                  shared constants (pages, country → region map)
  01_clean.py                reshape the raw export into a tidy table
  02_bot_filter.py           separate likely automated traffic from genuine visitors
  03_model.py                predictive models, validation, ranked drivers
  04_profiles.py             user profiles, friction map, AI roadmap, insights.json
  05_export_app_data.py      compact data bundle for the app
data/
  raw/                       USDA_Dataset_Raw.xlsx goes here (kept in the team Google Drive;
                             download it here before running run_pipeline.sh)
  processed/                 final datasets (see table below)
  app/                       the files the app reads (copied from processed/)
```

### Final datasets (`data/processed/`)

**Where to find them:** the full set (plus the raw workbook) is in the team Google Drive submission folder as `USDA_Group8_Final_Datasets.zip`. Unzip it into this repo's `data/` folder to restore `data/processed/` and `data/raw/`. The app only needs `data/app/`, which is in the repo.

The three row-level tables are gzip-compressed CSVs; open them with `pd.read_csv(...)` or any unzip tool.


| File | Contents |
|---|---|
| `usda_clean.csv.gz` | 36,630 non-empty rows: page × date × country × device with all GA4 metrics |
| `usda_flagged.csv.gz` | the same rows plus the 7 bot signals, anomaly score and `is_bot` |
| `model_rows.csv.gz` | genuine sessions on the six pages with model features, predicted engagement and profile |
| `bot_summary.csv`, `bot_signal_counts.csv`, `bot_top_sources.csv` | bot-filtering results |
| `model_metrics.csv`, `feature_importance.csv`, `driver_effects.csv`, `logit_odds_ratios.csv`, `logit_params.json` | model validation, ranked drivers, effects, coefficients |
| `profiles.csv`, `profile_page_matrix.csv`, `friction_pages.csv`, `ai_roadmap.csv` | profiles, friction map, roadmap |
| `insights.json` | every headline number in one file (grounding for the chatbot) |
| `dap_systemwide.json` | all-USDA-sites context from analytics.usa.gov (with source URLs and dates) |

---

## Technical execution

### 1. Data and cleaning (`01_clean.py`)
* Source: GSA Digital Analytics Program (GA4) export for USDA.gov, 8 Sep 2025 – 8 Sep 2026. Each sheet has a device-category header row (desktop / mobile / tablet / smart tv / Totals) above repeated metric blocks.
* Each sheet is unpivoted to one row per **page × date × country × device**; the grand-total row and the Totals block are dropped, and totals are recomputed from device rows.
* The export gives month and day only; the year is inferred from the date window (Sep 8 – Dec → 2025, Jan – Sep 7 → 2026).
* Rates are stored with their session-weighted numerators (`duration_x_sessions`, `views_x_sessions`, …) so any filter re-aggregates correctly.
* Cleaned totals reproduce the mid-term figures (15.2M scoped sessions; Radio 8.72M).

### 2. Separating bots from genuine users (`02_bot_filter.py`)
The extract is aggregated and has no IP, user-agent or browser fields, so we flag **rows whose behaviour looks automated**, not individual bots.

| Warning sign | Rule |
|---|---|
| Ultra-short visits | average session < 5 s |
| No returning visitors | returning share < 1% on 50+ sessions |
| Sessions without page views | < 0.5 views per session |
| Crawler-like depth | > 8 views per session or > 30 min average |
| Volume spike | > 10× the median day for that page/country/device, 500+ sessions |
| Foreign desktop monoculture | non-U.S. country sending ≥ 97% desktop traffic to the page (1,000+ sessions) |
| Single-page instant exit | exit rate ≥ 95% and ≤ 1.05 views per session |

* **Rule flag:** 2+ independent signs. "Under 5 s" and "instant exit" count as one, since a single real bounce produces both.
* **Anomaly flag:** an Isolation Forest (300 trees, 5% contamination, 8 behavioural features) marks the row anomalous **and** it shows at least one behavioural sign.
* **Volume alone never flags a row.** This keeps the Oct-2025 shutdown/SNAP surge of real U.S. visitors (5-minute average visits, 22% returning) as human traffic.
* **Bounce rate and engagement rate are never used as signals.** In GA4 bounce = 1 − engagement, so using them would bias the model target.
* Calibration was checked by hand on the largest sources: Radio traffic from Singapore (3 s visits, 0.1% returning, 100% desktop), China (50× spikes, 4% engaged) and Vietnam/Brazil/Bangladesh (sessions with no page views), plus a press-release crawler in Ireland (16-minute, 12-page sessions).

### 3. Predictive model (`03_model.py`)
* **Target:** GA4 engaged session (> 10 s, a key event, or 2+ page views), our proxy for effective self-service.
* **Unit:** each aggregated row is expanded into two weighted records (engaged / not engaged), so the classifier estimates the probability that a *session* is engaged. Weights are normalised to mean 1.
* **Candidate predictors:** page, device, visitor region (6 groups), month, day of week, returning-visitor share, demand index (log of the page's sessions that day vs its median day).
* **Leakage guard:** duration, views per session, bounce rate and event count are excluded, because GA4 uses them to define engagement. Referral source and language are not in the extract (limitation).
* **Models:** M0 page-only logistic regression (baseline), M1 logistic regression (selected), M2 histogram gradient boosting (non-linearity check).
* **Validation:** (a) 5-fold cross-validation **grouped by date**, so no day appears in both train and test; (b) **temporal holdout**: train Sep 2025 – May 2026, test Jun – Sep 2026. Metrics are session-weighted ROC AUC, log loss and Brier score.

| Validation | Model | AUC | Log loss | Brier |
|---|---|---|---|---|
| 5-fold CV by date | M0 Page-only | 0.572 ± 0.016 | 0.664 | 0.236 |
| 5-fold CV by date | **M1 Logistic** | **0.641 ± 0.012** | **0.654** | **0.231** |
| 5-fold CV by date | M2 Gradient boosting | 0.632 ± 0.042 | 0.666 | 0.236 |
| Temporal holdout | M0 Page-only | 0.608 | 0.647 | 0.227 |
| Temporal holdout | M1 Logistic | 0.634 | 0.650 | 0.229 |
| Temporal holdout | M2 Gradient boosting | 0.647 | 0.653 | 0.230 |

**Why logistic regression:** best AUC, log loss and Brier score in cross-validation and three times more stable across folds than gradient boosting. Gradient boosting is slightly ahead on the temporal holdout but behind in CV, so non-linear effects add nothing reliable and the interpretable model loses nothing. On unseen months, the ranking gain over the page-only model holds (+0.026 AUC) while probability calibration is no better than the baseline. This is expected with aggregated features and a seasonal shift; read the model for **ranking drivers**, not precise per-visit forecasts.

* **Ranked drivers:** permutation importance, i.e. the drop in session-weighted AUC when one predictor is shuffled, averaged over the CV folds. Gradient boosting ranks the same top two.
* **Effects:** average predicted engagement if every genuine session took a given value, holding the other predictors at their observed mix (`driver_effects.csv`).

### 4. Profiles, friction map, roadmap (`04_profiles.py`)
* Six mutually exclusive profiles defined by the ranked drivers (page intent → region → device), covering every genuine session on the six pages. Familiarity is reported within each profile (newcomer-heavy vs returning-heavy days).
* Likelihood of self-service = observed engagement rate and the out-of-fold model prediction.
* Friction map = engagement and exit by page × segment (device, origin, familiarity, weekend) against the Disaster Resource Center benchmark, with friction points and content gaps per page.
* AI roadmap initiatives are ordered by the strength of the driver they address.

### Limitations
Aggregated data (no individual sessions); bot flags are *likely automated* patterns, not confirmed bots; engagement is a proxy for task completion; no referral source or language fields; Veterans (from Jun 2026) and Product of USA have short histories; GA4 rounds small rows (multiples of ~14 sessions).

---

## Running locally

```bash
pip install -r requirements.txt
./run_pipeline.sh                 # optional: datasets are already included;
                                  # needs data/raw/USDA_Dataset_Raw.xlsx from the team Drive
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # add your Groq key
streamlit run app.py
```

## Deploying to Streamlit Community Cloud

1. Push this folder to a GitHub repository (`.streamlit/secrets.toml` is git-ignored; never commit the key).
2. On share.streamlit.io: **Create app** → pick the repo, branch, and `app.py` as the main file.
3. **Advanced settings → Secrets**: paste
   ```toml
   GROQ_API_KEY = "gsk_..."
   GROQ_MODEL = "llama-3.3-70b-versatile"
   DAP_API_KEY = "..."   # optional: free api.data.gov key for the live 2026 all-USDA trends
   ```
4. Deploy, then put the URL in the table at the top of this README and in `DEPLOYED_URL.txt`.

## The AI Strategy Assistant
* Uses the Groq chat-completions API with streaming. The assistant tab's settings panel lists every Groq chat model your key can access; `GROQ_MODEL` sets the default.
* Each request sends a system prompt with the assistant's rules plus a ~3,100-token **briefing** generated from `insights.json` (bot results, model metrics, ranked drivers, profiles, friction map, roadmap, DAP context). Users can view the briefing with *Show the briefing the assistant uses*.
* Rules: ground every number in the briefing; lead with the answer; name the profile, service, KPI and driver when recommending; state limitations; stay on topic.
* If no key is set, or the API fails during a demo, the assistant falls back to built-in answers drawn from the same data, so the live demo never breaks.
* Groq free-tier rate limits allow a few questions per minute; that is ample for a demo.
