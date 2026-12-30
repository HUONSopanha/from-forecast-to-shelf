# From Forecast to Shelf

**M5 Retail Demand Forecasting & Inventory Replenishment**

End-to-end time series forecasting and inventory optimization on the Walmart M5 dataset (`FOODS` category, store `CA_1`, top 50 Train-ranked items).

- **Course:** Time Series Analysis (TSA), Applied Mathematics and Statistics, ITC
- **Instructors:** Sim Tepmony · Nhim Malai
- **Team:** HEANG Piseth · HANG Muykhorng · HOUN Sopanha

---

## Where to Start (Teammate Reading Order)

1. **`M5_From_Forecast_to_Shelf_Everything.ipynb`** — Complete project summary covering data, EDA, models, inventory simulation, key numbers, and conclusions.
2. **`M5_Lecturer_Viewpoint_Report.ipynb`** — Maps each stage of the project to TSA Chapters 1–8 (specification, estimation, diagnostics, and limitations).
3. **`reports/slides/final_slides.html`** — Main 10-slide presentation deck (open in any browser; use Left/Right arrow keys).
4. **`reports/final_report.md`** — Formal technical report with all embedded figures (`01`–`07`).
5. **`reports/v2_final_report.md` & `notebooks/v2_tsa_forecast_to_shelf.ipynb`** — Extended per-item BIC/AIC SARIMAX order-selection analysis and Ljung–Box diagnostics.
6. **`dashboard/index.html`** — Interactive local inventory dashboard (run `python run_phase3_inventory.py --serve --port 8000`).

---

## Project Map: Every Folder & File Role

### Top-Level Files
| File | Role |
|---|---|
| `README.md` | Project overview, complete file/folder guide, results summary, and run commands |
| `requirements.txt` | Pinned Python dependencies for `.venv` |
| `run_phase1.py` | Runs Phase 1: builds the clean top-50 dataset and generates Train-only EDA figures and tables |
| `run_phase2_classical.py` | Runs Phase 2 (Classical): fits `naive`, `seasonal_naive`, `ets`, `sarimax`, and `croston`, then selects best per item |
| `run_phase2_lightgbm.py` | Runs Phase 2 (ML): trains global LightGBM models (`P10`/`P50`/`P90`) and reconciles store-level forecasts |
| `run_phase3_inventory.py` | Runs Phase 3: simulates 28-day `(s, S)` / ROP inventory policies and builds the dashboard (`--serve` to view) |
| `M5_From_Forecast_to_Shelf_Everything.ipynb` | All-in-one readable project summary notebook (v1 and v2 results, figures, and key takeaways) |
| `M5_Lecturer_Viewpoint_Report.ipynb` | Chapter-by-chapter TSA Chapters 1–8 course alignment and methodological limitations report |

### Folders at a Glance
| Folder | Role |
|---|---|
| `src/` | Core Python pipeline modules for Phase 1–3 data prep, EDA, forecasting, inventory replay, and dashboard generation |
| `scripts/` | Extended v2 scripts for 36-model per-item SARIMAX BIC/AIC grid selection, Ljung–Box diagnostics, and replay |
| `tests/` | Automated `pytest` verification suites for splits, leakage prevention, metrics, inventory formulas, and deliverables |
| `data/processed/` | Cleaned, scoped M5 CSV dataset (`97,050` rows), top-50 item ranking, and split metadata JSON |
| `dashboard/` | Self-contained offline HTML inventory explorer and its precomputed JSON payload |
| `docs/` | Reference notes on `P90` calibration, quantile averages, and classical benchmark setup |
| `notebooks/` | Runnable v2 TSA Chapters 1–8 summary notebook (`v2_tsa_forecast_to_shelf.ipynb`) |
| `reports/` | Technical reports, 10-slide offline HTML decks, figures (`01`–`07`), and all output CSV/JSON tables |

### Detailed File Reference

#### `src/` & `scripts/` (Code)
| File | Role |
|---|---|
| `src/__init__.py` | Marks `src` as a Python package |
| `src/phase1_data.py` | Loads raw M5 CSVs, selects top 50 `FOODS` items in `CA_1` on Train only, joins calendar/SNAP/prices without backfill |
| `src/phase1_eda.py` | Computes Train-only STL, ACF/PACF, ADF stationarity, SNAP/event/price effects, and exports figures `01`–`06` |
| `src/phase2_classical.py` | Implements `naive`, `seasonal_naive`, `ets`, custom CSS `sarimax(1,0,1)(1,1,1)[7]`, `croston`, and validation hybrid selection |
| `src/phase2_lightgbm.py` | Builds past-only lag/rolling features, trains LightGBM point + quantile models, runs recursive rollout and bottom-up reconciliation |
| `src/phase3_inventory.py` | Runs leak-free 28-day inventory replay (`SS`, `ROP`, `S`, `order_qty`) for LightGBM, Classical Hybrid, and Naive baseline |
| `src/phase3_dashboard.py` | Builds `dashboard/dashboard_data.json` and offline `dashboard/index.html`, and provides a local HTTP server |
| `scripts/run_v2_sarimax_selection.py` | Runs Train-only ACF/PACF/EACF/ADF identification and 36-candidate `(p,q,P,Q)` CSS-SARIMAX BIC/AIC selection per item |
| `scripts/run_v2_replay_and_coverage.py` | Evaluates selected v2 SARIMAX test `RMSSE`, empirical `P90` coverage, and 28-day inventory replay |

#### `tests/` (Verification)
| File | Role |
|---|---|
| `tests/test_phase1.py` | Checks Phase 1 dataset shape, chronological splits, source consistency, and Train-only EDA metrics |
| `tests/test_phase2_classical.py` | Checks classical model outputs, target-mask leakage invariance, SARIMAX lag-8 signs, and metric recomputation |
| `tests/test_phase2_lightgbm.py` | Checks LightGBM splits, recursive feature isolation, bottom-up reconciliation sums, and quantile ordering |
| `tests/test_phase3_inventory.py` | Checks RSS safety stock / ROP / S math, zero future-demand access, cost totals, and dashboard consistency |
| `tests/test_phase4_deliverables.py` | Checks report, 10 offline slides, dashboard screenshot, SHA-256 manifest, and number traceability |

#### `data/processed/`, `dashboard/`, `docs/`, `notebooks/`
| File | Role |
|---|---|
| `data/processed/m5_ca1_foods_top50_clean.csv` | Clean long-format dataset (`50` items × `1,941` days = `97,050` rows) |
| `data/processed/top50_items.csv` | Top 50 `FOODS` items in `CA_1` ranked strictly on Train sales |
| `data/processed/split_summary.json` | Exact date/day ranges, row counts, and validation-consistency metadata |
| `dashboard/index.html` | Self-contained offline HTML/SVG dashboard for portfolio and per-item inspection |
| `dashboard/dashboard_data.json` | Precomputed portfolio, per-item, and 28-day simulation series loaded by `index.html` |
| `docs/methodology_notes.md` | Reference notes on `P90` calibration, quantile means, and classical benchmark setup |
| `notebooks/v2_tsa_forecast_to_shelf.ipynb` | Runnable notebook loading v1 and v2 tables mapped to TSA Chapters 1–8 |

#### `reports/` (Reports, Slides, Figures & Tables)
| Path | Role |
|---|---|
| `reports/final_report.md` | Main technical report covering scope, EDA, forecasting, inventory replay, assumptions, and recommendations |
| `reports/v2_final_report.md` | Extended v2 report on per-item BIC/AIC SARIMAX selection, Ljung–Box diagnostics, and `P90` coverage |
| `reports/slides/final_slides.html` | Main 10-slide offline presentation deck (arrow-key navigation, print-to-PDF ready) |
| `reports/slides/slides_outline.md` | Structure outline for `final_slides.html` |
| `reports/slides/v2_final_slides.html` | Extended v2 10-slide offline presentation deck |
| `reports/slides/v2_slides_outline.md` | Structure outline and source index for `v2_final_slides.html` |
| `reports/figures/01_aggregate_sales_with_splits.png` | Aggregate daily sales with Train / Validation / Test split boundaries |
| `reports/figures/02_stl_decomposition_train.png` | Train-only STL decomposition (trend, seasonal, remainder) |
| `reports/figures/03_acf_pacf_train.png` | Train-only ACF and PACF plots showing weekly lag structure |
| `reports/figures/04_adf_stationarity_top50.png` | Distribution of Train-only ADF stationarity results across the 50 items |
| `reports/figures/05_event_and_snap_effects_train.png` | Average sales lift on SNAP days (`+9.43%`) and event days (`−2.53%`) |
| `reports/figures/06_price_effects_train.png` | Train-only price vs. sales scatter diagnostic (`r = 0.0245`) |
| `reports/figures/07_dashboard_screenshot.png` | Captured screenshot of the local inventory dashboard |
| `reports/tables/eda_summary_metrics.json` | Aggregate Train sales, daily mean, ADF stationary count, price correlation, and price availability |
| `reports/tables/item_summary_top50.csv` | Train summary statistics per item |
| `reports/tables/stl_summary.csv` | Trend/seasonal strengths and remainder std for aggregate and each item |
| `reports/tables/acf_pacf_summary.csv` | ACF and PACF values at lags `1, 7, 14, 21, 28, 35` |
| `reports/tables/adf_stationarity_results.csv` | ADF statistics and p-values (raw, first diff, seasonal diff) |
| `reports/tables/event_snap_price_effects.csv` | Event, SNAP, and price effect summary table |
| `reports/tables/phase2_classical_*.csv` | Classical validation/test forecasts, item metrics, family comparison, and test metrics |
| `reports/tables/phase2_lightgbm_*.csv` | LightGBM validation/test forecasts, reconciled dept/store forecasts, item metrics, and comparisons |
| `reports/tables/phase2_model_comparison.csv` | Unified benchmark comparison between Classical Hybrid and LightGBM |
| `reports/tables/phase3_assumptions.json` | Explicit synthetic inventory parameters (`L=3, R=1, h=$0.05, b=$1.50, K=$5.00`) and formulas |
| `reports/tables/phase3_policy_summary.csv` | Portfolio fill rate, stockout rate, lost sales, and cost breakdown per policy |
| `reports/tables/phase3_item_summary.csv` | Per-item inventory simulation metrics for each policy |
| `reports/tables/phase3_daily_simulation.csv` | Full 28-day × 50-item × 3-policy daily simulation trace (`4,200` rows) |
| `reports/tables/phase4_number_traceability.csv` | Maps every reported numeric claim in the main report and slides to its exact source cell |
| `reports/tables/phase13_sha256_manifest.csv` | SHA-256 checksums for Phase 1–3 output tables and split metadata |
| `reports/tables/v2_identification_summary.csv` | Train-only ADF, ACF, PACF, EACF, and `(d, D)` strata per item |
| `reports/tables/v2_candidate_order_metrics.csv` | AIC, BIC, convergence, and sample size across all `1,800` SARIMAX candidate fits (`36` × `50`) |
| `reports/tables/v2_selected_orders.csv` | Final BIC/validation-selected `(p,d,q)x(P,D,Q)[7]` orders per item |
| `reports/tables/v2_ljung_box_diagnostics.csv` | Residual Ljung–Box test statistics and p-values at lag 14 |
| `reports/tables/v2_forecast_metrics.csv` | Per-item test `RMSSE` for selected v2 SARIMAX models |
| `reports/tables/v2_coverage_metrics.csv` | Empirical `P90` coverage, interval width, and pinball loss for v2 SARIMAX |
| `reports/tables/v2_inventory_policy_summary.csv` | Portfolio inventory replay summary for `v2_sarimax` |
| `reports/tables/v2_inventory_item_summary.csv` | Per-item inventory replay metrics for `v2_sarimax` |
| `reports/tables/v2_inventory_daily_simulation.csv` | Daily 28-day replay trace for `v2_sarimax` (`1,400` rows) |
| `reports/tables/v2_item_checkpoints.csv` | Completion status and selected order string per item from `run_v2_sarimax_selection.py` |
| `reports/tables/v2_figures_manifest.csv` | Manifest file for v2 outputs |

---

## Key Findings

Forecast accuracy and inventory cost do not have the same winner:

| Policy | Test Item RMSSE | Store RMSSE | P90 Coverage | Fill Rate | Stockout Rate | Lost Units | Total Cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| **LightGBM (`tweedie_n250`)** | **0.614** | **0.248** | 0.995 | **98.85%** | **2.57%** | **247** | $9,909.80 |
| **v1 Classical Hybrid (`classical_best_per_item`)** | 0.674 | 0.385 | 0.988 | 97.31% | 4.93% | 578 | **$7,508.10** |
| **v2 SARIMAX (per-item BIC/AIC order)** | 0.668 | — | 0.864 | 92.47% | 11.93% | 1,616 | $7,714.10 |
| **Naive Baseline (`naive_trailing_mean`)** | — | — | — | 75.22% | 30.43% | 5,321 | $11,876.50 |

- **Highest forecast accuracy & service:** LightGBM achieves the lowest item/store error (`0.614` / `0.248`) and highest fill rate (`98.85%`), but conservative `P90` intervals lead to higher safety stock and holding cost (`$4,389.30`).
- **Lowest simulated cost:** v1 Classical Hybrid achieves the lowest total cost (`$7,508.10`) under the assumed cost parameters because its tighter `P90` intervals (`38.98` vs. `58.89`) hold less buffer stock.
- **Per-item SARIMAX extension (v2):** Selecting `(p,q,P,Q)` per item via BIC/AIC improves point `RMSSE` slightly (`0.674 → 0.668`), while Gaussian CSS `P90` intervals undercover (`0.864` vs. nominal `0.90`), lowering fill rate to `92.47%`.
- **Core takeaway:** Policy selection is a **service-vs-cost trade-off** governed by the true stockout penalty and interval calibration.

---

## Scope & Chronological Splits

- **Source dataset:** `D:\I5\TSA\M5\m5-forecasting-accuracy` (read-only)
- **Processed dataset:** `data/processed/m5_ca1_foods_top50_clean.csv` (`97,050` rows = `50` items × `1,941` days)
- **Leak-free splits:**
  - **Train:** `d_1..d_1885` (`2011-01-29` to `2016-03-27`, `1,885` days / `94,250` rows) — EDA, item ranking, model fitting
  - **Validation:** `d_1886..d_1913` (`2016-03-28` to `2016-04-24`, `28` days / `1,400` rows) — model & tie-break selection
  - **Test:** `d_1914..d_1941` (`2016-04-25` to `2016-05-22`, `28` days / `1,400` rows) — final holdout evaluation & 28-day inventory replay

Prices remain `NaN` prior to item availability (`price_available = 0`) with no future backfill.

---

## Getting Started

### Prerequisites

Python 3.13 with `.venv` installed from `requirements.txt`.

### Run the Core Pipeline

```powershell
# Phase 1: Clean dataset & Train-only EDA
.venv\Scripts\python.exe run_phase1.py

# Phase 2: Classical & LightGBM forecasting
.venv\Scripts\python.exe run_phase2_classical.py
.venv\Scripts\python.exe run_phase2_lightgbm.py

# Phase 3: Inventory simulation & dashboard build
.venv\Scripts\python.exe run_phase3_inventory.py
```

### Run the Extended v2 SARIMAX Selection & Replay

```powershell
.venv\Scripts\python.exe scripts/run_v2_sarimax_selection.py
.venv\Scripts\python.exe scripts/run_v2_replay_and_coverage.py
```

### Launch the Local Dashboard & Slides

```powershell
.venv\Scripts\python.exe run_phase3_inventory.py --serve --port 8000
```

Open `http://127.0.0.1:8000` in your browser for the dashboard, or open `reports/slides/final_slides.html` / `reports/slides/v2_final_slides.html` directly for the 10-slide decks.

### Run Tests

```powershell
.venv\Scripts\pytest.exe -v
```

---

## Assumptions & Limitations

- **Synthetic inventory parameters:** M5 contains no real on-hand stock, supplier lead times, open orders, or cost accounting. Simulation uses fixed defaults: `L = 3` days, `R = 1` day, `h = $0.05`/unit/day, `b = $1.50`/unit lost, `K = $5.00`/order, lost sales (no backorders), and starting stock `ceil(3 × validation mean demand)`.
- **Interval calibration:** v1 `P90` coverage is conservative (`~0.99` vs. nominal `0.90`, inflating holding cost), while v2 Gaussian `P90` coverage is below nominal (`0.864`); conformal or empirical recalibration is recommended before operational deployment.
- **Residual autocorrelation:** Ljung–Box tests at lag 14 reject white-noise residuals across all 50 selected SARIMAX models due to intermittent daily counts and non-Gaussian retail demand.
- **Narrow scope:** Single store (`CA_1`), single category (`FOODS`), top 50 items only.
