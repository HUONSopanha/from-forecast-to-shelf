# Forecast to Shelf (v2) — SARIMAX Order Selection & Inventory Report

## Executive result

Selected-order CSS-SARIMAX has RMSSE **0.668** (0.66766) versus frozen v1 Classical **0.674** and LightGBM **0.614**. P90 coverage is **0.864** (1,210/1,400) versus nominal **0.90**. Inventory is v2 fill **92.47%**, stockout **11.93%**, cost **$7,714.10**; v1 Classical is **97.31% / 4.93% / $7,508.10** and LightGBM **98.85% / 2.57% / $9,909.80**.

## TSA Chapters 1-8

### 1. Data, scope, and splits
50 FOODS items, 1,941 days, 97,050 rows; train 1,885d/94,250 rows, validation 28d/1,400, test 28d/1,400.

### 2. Identification
Train-only ACF/PACF/EACF/ADF. Differencing strata: (0,0)=25, (0,1)=21, (1,0)=1, (1,1)=3.

### 3. Specification
Weekly m=7; p,q ∈ {0,1,2}, P,Q ∈ {0,1}; exog `snap_CA, has_event, sell_price, price_available`.

### 4. CSS estimation and order selection
`MAX_LAG=7`, sample size 1,878, 36 candidates/item, 1,784/1,800 finite AIC/BIC and 140/1,800 converged. AIC/BIC agree 46/50; AIC/final agree 45/50. Tie-break items: FOODS_2_347, FOODS_3_694, FOODS_3_755. Modal order (2,0,0)x(1,1,1)7: 11/50 (22%).

### 5. Residual diagnostics
Ljung-Box rejects independence for **50/50** selected models at lag 14 (p<0.05; max p=0.01764). Persistent autocorrelation/intermittent-demand/non-Gaussian dynamics limit Gaussian P90 and safety-stock interpretation.

### 6. Accuracy and P90 coverage
V2 RMSSE **0.668** (0.66766) is a modest 0.006 improvement over Classical, but trails LightGBM. P90 empirical coverage **0.864** (1,210/1,400) is below nominal **0.90** and is a calibration limitation.

### 7. Inventory replay and cost-service trade-off
Assumptions: **L=3, R=1, h=$0.05, b=$1.50, K=$5.00**; preserved demand trace 21,473 units. Policy uses p90−p50 once, with no added z·σ buffer or second L+R variance term.

| Policy | Fill rate | Stockout rate | Total cost |
|---|---:|---:|---:|
| v2 SARIMAX | 92.47% | 11.93% | $7,714.10 |
| v1 Classical Hybrid | 97.31% | 4.93% | $7,508.10 |
| v1 LightGBM | 98.85% | 2.57% | $9,909.80 |

This is an honest trade-off: v2 is neither the best service policy nor the lowest-cost policy in this replay; LightGBM buys the highest service at the highest cost.

### 8. Limitations and deployment decisions
All-reject diagnostics, CSS `MAX_LAG=7`, P90 under-coverage, and the small RMSSE gain constrain claims. Use SARIMAX where transparent diagnostics matter; prefer LightGBM where service/accuracy justifies replay cost, subject to calibration review.

## Metric-level traceability matrix

| Headline number | Exact source file and cell/field |
|---|---|
| 50 items; 1,941 days; 97,050 rows; split sizes | `data/processed/split_summary.json`, `n_items`, `n_days`, `n_rows`, split fields |
| (d,D)=25/21/1/3 | `reports/tables/v2_selected_orders.csv`, counts of `d`,`D` |
| 36 candidates; 1,784 finite; 140 converged; sample 1,878 | `reports/tables/v2_candidate_order_metrics.csv`, `AIC`,`BIC`,`converged`,`sample_size` |
| AIC/BIC 46/50; AIC/final 45/50; modal 11/50 | `v2_candidate_order_metrics.csv` and `v2_selected_orders.csv`, minimum and selected order fields |
| Ljung-Box 50/50, lag 14, max p .01764 | `reports/tables/v2_ljung_box_diagnostics.csv`, `ljung_box_lag`,`ljung_box_pvalue` |
| RMSSE v2 .66766/.668; Classical .674; LightGBM .614 | `v2_forecast_metrics.csv` and `v2_coverage_metrics.csv`, aggregate RMSSE fields |
| P90 1,210/1,400=.8643; nominal .90 | `reports/tables/v2_coverage_metrics.csv`, aggregate `coverage`,`nominal_coverage` |
| V2 inventory 92.47%/11.93%/$7,714.10 | `v2_inventory_policy_summary.csv`, row `v2_sarimax`, `fill_rate`,`stockout_rate`,`total_cost` |
| V1 Classical 97.31%/4.93%/$7,508.10 | same file, row `v1_classical`, same fields |
| V1 LightGBM 98.85%/2.57%/$9,909.80 | same file, row `v1_lightgbm`, same fields |
| L=3,R=1,h=.05,b=1.50,K=5.00 | `phase3_assumptions.json`, named assumption fields |
