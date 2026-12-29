# From Forecast to Shelf

## Executive summary

This Phase 4 synthesis covers M5 FOODS in CA_1 for the top 50 Train-ranked items. LightGBM (`tweedie_n250`) is the best forecast and service policy: test item RMSSE 0.614, store RMSSE 0.248, 98.85% fill, 2.57% stockout, and $9,909.80 simulated cost. Classical Hybrid (`classical_best_per_item`) has RMSSE 0.674, 97.31% fill, 4.93% stockout, and the lowest simulated cost, $7,508.10. Naive is the weakest baseline: 75.22% fill, 30.43% stockout, and $11,876.50. The decision is a service-vs-cost trade-off governed by stockout penalty.

## Scope and pipeline

The leak-free workflow is: train-only EDA → classical and LightGBM forecasts → inventory replay with lead-time/review replenishment. Fixed splits are train 1,885 days (94,250 rows), validation 28 days (1,400 rows), and test 28 days (1,400 rows). The scoped data contain 97,050 rows, 50 items, and 1,941 days.

Train-only EDA found 1,622,034 units (860.50/day), seasonal strength 0.766, 46/50 raw item series stationary at α=0.05, SNAP lift +9.43%, and event lift −2.53%.

## Forecast results

LightGBM test item RMSSE is 0.614 (RMSE 7.028, MAE 5.073), store RMSSE 0.248, with P90 coverage 0.995. Classical Hybrid item RMSSE is 0.674 (RMSE 8.322, MAE 5.789), store bottom-up RMSSE 0.385, with P90 coverage 0.9879. Coverage is conservative at approximately 0.99 versus nominal 0.90.

## Inventory replay

Across 21,473 demand units, LightGBM delivers 98.85% fill, 2.57% stockout, 247 lost units, and $9,909.80 total cost. Classical delivers 97.31% fill, 4.93% stockout, 578 lost units, and $7,508.10. Naive delivers 75.22% fill, 30.43% stockout, 5,321 lost units, and $11,876.50. Classical costs less because its tighter P90 interval (mean 38.98 versus LightGBM 58.89) produces less safety stock and holding cost. Naive’s stockout penalty is $7,981.50.

## Explicit assumptions

`L=3` days, `R=1` day, `h=$0.05`/unit/day, `b=$1.50`/unit lost, and `K=$5.00`/order. Starting stock is `ceil(3 × validation mean demand)`, opening orders are zero, sales are lost (no backorders), and RSS safety stock is non-double-counting: `SS = sqrt(sum(max(0, p90 − p50)^2))` across lead-time days. These are synthetic simulation defaults.

## Limitations and risks

1. Narrow scope: one store (CA_1), one category (FOODS), top 50 items; results are not directly generalizable.
2. Conservative P90 coverage is approximately 0.99 versus nominal 0.90 (LightGBM 0.995; Classical 0.9879), inflating safety stock and LightGBM holding cost ($4,389.30).
3. M5 has no real on-hand inventory, supplier lead times, open orders, or cost accounting; Phase 3 figures are synthetic under the assumptions above.

## Figures and dashboard

The Phase 1 figures and the real local dashboard capture are embedded below.

![Aggregate sales with train/validation/test splits](figures/01_aggregate_sales_with_splits.png)

![STL decomposition on the training period](figures/02_stl_decomposition_train.png)

![Training-period ACF and PACF](figures/03_acf_pacf_train.png)

![ADF stationarity across the top 50 items](figures/04_adf_stationarity_top50.png)

![Event and SNAP effects in training](figures/05_event_and_snap_effects_train.png)

![Price effects in training](figures/06_price_effects_train.png)

![Dashboard screenshot](figures/07_dashboard_screenshot.png)

## Recommendation

Use LightGBM when stockouts are costly or service-level SLAs are strict. Use Classical when holding cost dominates under the current interval calibration. Recalibrate P90 coverage using conformal or empirical scaling before operational rollout. All numeric claims are audited in `reports/tables/phase4_number_traceability.csv`.

## Team

HEANG Piseth · HANG Muykhorng · HOUN Sopanha
