# From Forecast to Shelf

**M5 Retail Demand Forecasting & Inventory Replenishment**

End-to-end time series forecasting and inventory optimization on the Walmart M5 dataset (`FOODS` category, store `CA_1`, top 50 Train-ranked items).

- **Course:** Time Series Analysis (TSA), Applied Mathematics and Statistics, ITC
- **Team:** HEANG Piseth · HANG Muykhorng · HOUN Sopanha

---

## Guide for Teammates: What Each Folder & File Does

### Start Here (Best Files to Read First)
- **`M5_From_Forecast_to_Shelf_Everything.ipynb`** — Complete easy-to-read summary of the whole project (story, numbers, figures, oral Q&A).
- **`M5_Lecturer_Viewpoint_Report.ipynb`** — Maps our project directly to TSA Chapters 1–8 and prepares answers for lecturer questions.
- **`reports/slides/final_slides.html`** — 10-slide presentation (open in any browser; use Left/Right arrow keys).
- **`reports/final_report.md`** — Formal technical report with all embedded figures and findings.
- **`dashboard/index.html`** — Interactive local inventory dashboard (serve with `run_phase3_inventory.py --serve --port 8000`).

### Top-Level Files
| File | Role |
|---|---|
| `README.md` | Project overview, file guide, results summary, and run commands |
| `requirements.txt` | Pinned Python dependencies for `.venv` |
| `run_phase1.py` | Runs Phase 1: builds the clean top-50 dataset and generates Train-only EDA plots/tables |
| `run_phase2_classical.py` | Runs Phase 2 (Classical): fits `naive`, `seasonal_naive`, `ets`, `sarimax`, `croston`, and selects best per item |
| `run_phase2_lightgbm.py` | Runs Phase 2 (ML): trains global LightGBM models (`P10`/`P50`/`P90`) and reconciles store forecasts |
| `run_phase3_inventory.py` | Runs Phase 3: simulates 28-day `(s, S)` / ROP inventory policies and builds the dashboard (`--serve` to view) |
| `M5_From_Forecast_to_Shelf_Everything.ipynb` | All-in-one readable project summary and oral Q&A notebook |
| `M5_Lecturer_Viewpoint_Report.ipynb` | Chapter-by-chapter TSA course alignment, limitations, and defense Q&A notebook |

### Folders Overview
| Folder | Role |
|---|---|
| `src/` | Core Python source modules for data prep, EDA, forecasting, inventory replay, and dashboard generation |
| `tests/` | Automated `pytest` verification suites checking splits, leakage rules, metrics, inventory math, and report numbers |
| `data/processed/` | Cleaned, scoped M5 CSV dataset (`97,050` rows), top-50 item ranking, and split metadata JSON |
| `dashboard/` | Offline interactive HTML inventory explorer and its precomputed JSON payload |
| `docs/` | Supporting methodology and calibration notes |
| `reports/` | Final report, 10-slide deck, figures (`01`–`07`), and all output CSV/JSON tables |

### Detailed File Roles

#### `src/` (Pipeline Code)
| File | Role |
|---|---|
| `src/__init__.py` | Marks `src` as a Python package |
| `src/phase1_data.py` | Loads raw M5 CSVs, selects top 50 `FOODS` items in `CA_1` using Train only, joins calendar/SNAP/prices without backfill |
| `src/phase1_eda.py` | Computes Train-only STL, ACF/PACF, ADF stationarity, SNAP/event/price effects, and saves figures `01`–`06` |
| `src/phase2_classical.py` | Implements `naive`, `seasonal_naive`, `ets`, custom CSS `sarimax(1,0,1)(1,1,1)[7]`, `croston`, and validation hybrid selection |
| `src/phase2_lightgbm.py` | Builds past-only lag/rolling features, trains LightGBM point + quantile models, runs recursive forecasts and bottom-up reconciliation |
| `src/phase3_inventory.py` | Runs leak-free 28-day inventory replay (`SS`, `ROP`, `S`, `order_qty`) for LightGBM, Classical Hybrid, and Naive baseline |
| `src/phase3_dashboard.py` | Generates `dashboard/dashboard_data.json` and offline `dashboard/index.html`, and provides local HTTP server |

#### `tests/` (Verification Suites)
| File | Role |
|---|---|
| `tests/test_phase1.py` | Verifies Phase 1 dataset shape, exact splits, source consistency, and Train-only EDA calculations |
| `tests/test_phase2_classical.py` | Verifies classical model outputs, no-leakage target masking, SARIMAX lag-8 signs, and metric recomputation |
| `tests/test_phase2_lightgbm.py` | Verifies LightGBM splits, recursive feature isolation, bottom-up reconciliation sums, and quantile ordering |
| `tests/test_phase3_inventory.py` | Verifies RSS safety stock / ROP / S formulas, zero future-demand leakage, cost totals, and dashboard consistency |
| `tests/test_phase4_deliverables.py` | Verifies report, 10 offline slides, dashboard screenshot, SHA-256 manifest, and number traceability |

#### `data/processed/` & `docs/` & `dashboard/`
| File | Role |
|---|---|
| `data/processed/m5_ca1_foods_top50_clean.csv` | Clean long-format dataset (`50` items × `1,941` days = `97,050` rows) |
| `data/processed/top50_items.csv` | Top 50 `FOODS` items in `CA_1` ranked strictly on Train sales |
| `data/processed/split_summary.json` | Exact date/day ranges, row counts, and validation-consistency metadata |
| `docs/methodology_notes.md` | Reference notes on `P90` calibration, quantile means, and classical benchmark selection |
| `dashboard/index.html` | Self-contained offline HTML/SVG dashboard for portfolio and per-item inspection |
| `dashboard/dashboard_data.json` | Precomputed portfolio, per-item, and 28-day series data loaded by `index.html` |

#### `reports/` (Report, Slides, Figures & Tables)
| Path | Role |
|---|---|
| `reports/final_report.md` | Final synthesis report covering scope, EDA, forecasting, inventory replay, assumptions, and recommendations |
| `reports/slides/final_slides.html` | Offline 10-slide presentation deck (supports arrow-key navigation and print-to-PDF) |
| `reports/slides/slides_outline.md` | Short 10-slide structure outline |
| `reports/figures/01_aggregate_sales_with_splits.png` | Aggregate daily sales with Train / Validation / Test split boundaries |
| `reports/figures/02_stl_decomposition_train.png` | Train-only STL decomposition (trend, seasonal, remainder) |
| `reports/figures/03_acf_pacf_train.png` | Train-only ACF and PACF plots showing weekly seasonal lag structure |
| `reports/figures/04_adf_stationarity_top50.png` | Histogram of Train-only ADF stationarity results across the 50 items |
| `reports/figures/05_event_and_snap_effects_train.png` | Average sales lift on SNAP days (`+9.43%`) and event days (`−2.53%`) |
| `reports/figures/06_price_effects_train.png` | Train-only price vs. sales scatter diagnostic (`r = 0.0245`) |
| `reports/figures/07_dashboard_screenshot.png` | Captured screenshot of the local inventory dashboard |
| `reports/tables/eda_summary_metrics.json` | Aggregate Train sales, daily mean, ADF stationary count, price correlation, and price availability rate |
| `reports/tables/item_summary_top50.csv` | Train summary statistics per item |
| `reports/tables/stl_summary.csv` | Trend/seasonal strengths and remainder std for aggregate and each item |
| `reports/tables/acf_pacf_summary.csv` | ACF and PACF values at lags `1, 7, 14, 21, 28, 35` |
| `reports/tables/adf_stationarity_results.csv` | ADF statistics and p-values (raw, first diff, seasonal diff) |
| `reports/tables/event_snap_price_effects.csv` | Event, SNAP, and price effect summary table |
| `reports/tables/phase2_classical_*.csv` | Classical validation/test forecasts, item metrics, family comparison, and test metrics |
| `reports/tables/phase2_lightgbm_*.csv` | LightGBM validation/test forecasts, reconciled dept/store forecasts, item metrics, and comparison tables |
| `reports/tables/phase2_model_comparison.csv` | Unified benchmark comparison between Classical Hybrid and LightGBM |
| `reports/tables/phase3_assumptions.json` | Explicit synthetic inventory parameters (`L=3, R=1, h=$0.05, b=$1.50, K=$5.00`) and formulas |
| `reports/tables/phase3_policy_summary.csv` | Portfolio fill rate, stockout rate, lost sales, and cost breakdown per policy |
| `reports/tables/phase3_item_summary.csv` | Per-item inventory simulation metrics for each policy |
| `reports/tables/phase3_daily_simulation.csv` | Full 28-day × 50-item × 3-policy daily simulation trace (`4,200` rows) |
| `reports/tables/phase4_number_traceability.csv` | Maps every reported numeric claim in the report and slides back to its exact source cell |
| `reports/tables/phase13_sha256_manifest.csv` | SHA-256 checksums for verified Phase 1–3 artifacts |

---

## Key Findings

Forecast accuracy and inventory cost do not have the same winner:

| Policy | Test Item RMSSE | Store RMSSE | Fill Rate | Stockout Rate | Lost Units | Total Cost |
|---|---:|---:|---:|---:|---:|---:|
| **LightGBM (`tweedie_n250`)** | **0.614** | **0.248** | **98.85%** | **2.57%** | **247** | $9,909.80 |
| **Classical Hybrid (`classical_best_per_item`)** | 0.674 | 0.385 | 97.31% | 4.93% | 578 | **$7,508.10** |
| **Naive Baseline (`naive_trailing_mean`)** | — | — | 75.22% | 30.43% | 5,321 | $11,876.50 |

- **Best forecast & highest service:** LightGBM achieves the lowest item/store error and highest fill rate (`98.85%`), but wider `P90` intervals lead to higher safety stock and holding cost (`$4,389.30`).
- **Lowest simulated cost:** Classical Hybrid achieves the lowest total cost (`$7,508.10`) under the assumed cost parameters because its tighter `P90` intervals hold less buffer stock.
- **Takeaway:** Choosing between models is a **service-vs-cost trade-off** governed by the real stockout penalty.

---

## Scope & Data Splits

- **Source dataset:** `D:\I5\TSA\M5\m5-forecasting-accuracy` (read-only)
- **Processed dataset:** `data/processed/m5_ca1_foods_top50_clean.csv` (`97,050` rows = `50` items × `1,941` days)
- **Chronological splits (leak-free):**
  - **Train:** `d_1..d_1885` (`2011-01-29` to `2016-03-27`, `1,885` days / `94,250` rows) — EDA, item ranking, model fitting
  - **Validation:** `d_1886..d_1913` (`2016-03-28` to `2016-04-24`, `28` days / `1,400` rows) — model selection
  - **Test:** `d_1914..d_1941` (`2016-04-25` to `2016-05-22`, `28` days / `1,400` rows) — final holdout evaluation & 28-day inventory replay

Prices remain `NaN` prior to item availability (`price_available = 0`) with no future backfill.

---

## Getting Started

### Prerequisites

Python 3.13 with `.venv` configured from `requirements.txt`.

### Run the Pipeline

```powershell
# Phase 1: Clean dataset & Train-only EDA
.venv\Scripts\python.exe run_phase1.py

# Phase 2: Classical & LightGBM forecasting
.venv\Scripts\python.exe run_phase2_classical.py
.venv\Scripts\python.exe run_phase2_lightgbm.py

# Phase 3: Inventory simulation & dashboard build
.venv\Scripts\python.exe run_phase3_inventory.py
```

### Launch the Local Dashboard

```powershell
.venv\Scripts\python.exe run_phase3_inventory.py --serve --port 8000
```

Then open `http://127.0.0.1:8000` in your browser, or open `reports/slides/final_slides.html` directly for the 10-slide presentation.

### Run Tests

```powershell
.venv\Scripts\pytest.exe -v
```

---

## Assumptions & Limitations

- **Synthetic inventory defaults:** M5 provides no real on-hand stock, supplier lead times, open orders, or cost accounting. Simulation uses fixed defaults: `L = 3` days, `R = 1` day, `h = $0.05`/unit/day, `b = $1.50`/unit lost, `K = $5.00`/order, lost sales (no backorders), and starting stock `ceil(3 × validation mean demand)`.
- **Conservative intervals:** `P90` coverage is `0.995` (LightGBM) and `0.9879` (Classical) versus nominal `0.90`, inflating safety stock and holding cost; conformal or empirical recalibration is recommended before operational deployment.
- **Narrow scope:** Single store (`CA_1`), single category (`FOODS`), top 50 items only.
