# Methodology & Reference Notes

Project: **From Forecast to Shelf** — M5 Demand Forecasting & Inventory Optimization (`FOODS` / `CA_1` Top 50)  
Team: HEANG Piseth · HANG Muykhorng · HOUN Sopanha  
Date: `2026-12-29`

## 1. Overview and Calibration

- Conservative $P_{90}$ coverage (~`0.99` vs nominal `0.90`): Phase 2 test `coverage_p90` is `0.995` for LightGBM and `0.9879` for Classical Hybrid, inflating safety stock and holding cost in the inventory replay.
- Mean test forecast quantiles across the 50 items × 28 test days:
  - LightGBM (`tweedie_n250`): mean `p50` = `13.71`, mean `p90` = `58.89`
  - Classical Hybrid (`classical_best_per_item`): mean `p50` = `14.45`, mean `p90` = `38.98`

## 2. EDA and Benchmark Notes

- Raw item ADF stationary count ($\alpha=0.05$): `46` / `50` items (`0.05` significance threshold).
- Classical selection evaluated 5 classical families (`naive`, `seasonal_naive`, `ets`, `sarimax`, `croston`) on validation (`d_1886..d_1913`) to form the per-item hybrid (`classical_best_per_item`).
- Presentation Date (`2026-12-29`).
