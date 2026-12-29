"""Leak-free global LightGBM forecasting for the M5 FOODS/CA_1 top 50."""

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "processed" / "m5_ca1_foods_top50_clean.csv"
OUT = ROOT / "reports" / "tables"
HORIZON = 28
TRAIN_END = 1885
VAL_END = 1913
TEST_END = 1941
POINT_OBJECTIVES = ("regression", "poisson", "tweedie")
ITERATION_CANDIDATES = (100, 250)
FORECAST_COLUMNS = [
    "item_id",
    "dept_id",
    "d",
    "date",
    "split",
    "model_name",
    "y_true",
    "y_pred",
    "p10",
    "p50",
    "p90",
]
RECONCILED_COLUMNS = [
    "level",
    "series_id",
    "d",
    "date",
    "split",
    "model_name",
    "y_true",
    "y_pred",
    "p10",
    "p50",
    "p90",
]
TARGET_FEATURES = [
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_std_7",
    "rolling_mean_28",
    "rolling_std_28",
    "rolling_nonzero_rate_28",
]
KNOWN_FEATURES = [
    "wday",
    "month",
    "year",
    "day_of_month",
    "wday_sin",
    "wday_cos",
    "month_sin",
    "month_cos",
    "day_sin",
    "day_cos",
    "snap_CA",
    "has_event",
    "event_name_code",
    "event_type_code",
    "item_code",
    "dept_code",
    "sell_price",
    "price_available",
    "price_ratio",
    "price_momentum_7",
]
FEATURE_COLUMNS = TARGET_FEATURES + KNOWN_FEATURES
ARTIFACT_NAMES = (
    "phase2_lightgbm_val_forecasts.csv",
    "phase2_lightgbm_test_forecasts.csv",
    "phase2_lightgbm_reconciled_forecasts.csv",
    "phase2_lightgbm_val_metrics.csv",
    "phase2_lightgbm_test_metrics.csv",
    "phase2_lightgbm_item_metrics.csv",
    "phase2_lightgbm_comparison.csv",
)


def load_data(path=INPUT):
    """Load and validate the immutable processed Phase 1 dataset."""
    data = pd.read_csv(path)
    required = {
        "item_id",
        "dept_id",
        "d",
        "date",
        "sales",
        "wday",
        "month",
        "year",
        "event_name_1",
        "event_type_1",
        "has_event",
        "snap_CA",
        "sell_price",
        "price_available",
    }
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Processed input is missing required columns: {sorted(missing)}")
    data = data.copy()
    data["day"] = data["d"].str.removeprefix("d_").astype(int)
    data["date"] = pd.to_datetime(data["date"])
    data = data.sort_values(["item_id", "day"]).reset_index(drop=True)
    validate_splits(data)
    return data


def validate_splits(data):
    """Raise unless the input has the exact approved day/date boundaries."""
    expected = {
        "train": (1, 1885, "2011-01-29", "2016-03-27", 94250),
        "val": (1886, 1913, "2016-03-28", "2016-04-24", 1400),
        "test": (1914, 1941, "2016-04-25", "2016-05-22", 1400),
    }
    if len(data) != 97050 or data["item_id"].nunique() != 50:
        raise ValueError("Expected 97,050 rows for 50 items.")
    for split, (start, end, start_date, end_date, rows) in expected.items():
        subset = data.loc[data["day"].between(start, end)]
        if len(subset) != rows:
            raise ValueError(f"{split} must contain exactly {rows} rows.")
        if subset["date"].min().date().isoformat() != start_date:
            raise ValueError(f"{split} start date does not match the approved split.")
        if subset["date"].max().date().isoformat() != end_date:
            raise ValueError(f"{split} end date does not match the approved split.")
        if subset["split"].ne(split).any():
            raise ValueError(f"Input split labels disagree with approved {split} days.")


def fit_encoder(data):
    """Create stable category codes using training-period values only."""
    train = data.loc[data["day"] <= TRAIN_END]
    columns = {
        "item_id": "item_code",
        "dept_id": "dept_code",
        "event_name_1": "event_name_code",
        "event_type_1": "event_type_code",
    }
    mappings = {}
    for source in columns:
        values = train[source].fillna("None").astype(str).unique()
        mappings[source] = {value: index for index, value in enumerate(sorted(values))}
    return mappings


def build_known_features(data, encoder):
    """Build calendar, static, event, and past-only price covariates."""
    features = pd.DataFrame(index=data.index)
    features["wday"] = pd.to_numeric(data["wday"], errors="coerce")
    features["month"] = pd.to_numeric(data["month"], errors="coerce")
    features["year"] = pd.to_numeric(data["year"], errors="coerce")
    day_of_month = data["date"].dt.day.astype(float)
    features["day_of_month"] = day_of_month
    features["wday_sin"] = np.sin(2.0 * np.pi * features["wday"] / 7.0)
    features["wday_cos"] = np.cos(2.0 * np.pi * features["wday"] / 7.0)
    features["month_sin"] = np.sin(2.0 * np.pi * (features["month"] - 1.0) / 12.0)
    features["month_cos"] = np.cos(2.0 * np.pi * (features["month"] - 1.0) / 12.0)
    features["day_sin"] = np.sin(2.0 * np.pi * (day_of_month - 1.0) / 31.0)
    features["day_cos"] = np.cos(2.0 * np.pi * (day_of_month - 1.0) / 31.0)
    features["snap_CA"] = pd.to_numeric(data["snap_CA"], errors="coerce")
    features["has_event"] = pd.to_numeric(data["has_event"], errors="coerce")
    for source, target in (
        ("item_id", "item_code"),
        ("dept_id", "dept_code"),
        ("event_name_1", "event_name_code"),
        ("event_type_1", "event_type_code"),
    ):
        mapping = encoder[source]
        features[target] = (
            data[source].fillna("None").astype(str).map(mapping).fillna(-1).astype(float)
        )

    price = pd.to_numeric(data["sell_price"], errors="coerce")
    features["sell_price"] = price
    features["price_available"] = pd.to_numeric(data["price_available"], errors="coerce")
    features["price_ratio"] = np.nan
    features["price_momentum_7"] = np.nan
    for _, indices in data.groupby("item_id", sort=False).indices.items():
        item_price = price.iloc[indices]
        past_mean = item_price.shift(1).expanding(min_periods=1).mean()
        ratio = item_price.div(past_mean.where(past_mean > 0))
        lagged_price = item_price.shift(7)
        momentum = item_price.div(lagged_price.where(lagged_price > 0)).sub(1.0)
        features.loc[indices, "price_ratio"] = ratio.to_numpy()
        features.loc[indices, "price_momentum_7"] = momentum.to_numpy()
    return features[KNOWN_FEATURES].astype(float)


def _target_feature_array(history):
    """Summarize sales strictly before the prediction day."""
    values = np.asarray(history, dtype=float)
    lags = [values[-lag] if len(values) >= lag else np.nan for lag in (1, 7, 14, 28)]
    last7 = values[-7:]
    last28 = values[-28:]
    rolling = [
        float(np.mean(last7)) if len(last7) else np.nan,
        float(np.std(last7, ddof=1)) if len(last7) > 1 else np.nan,
        float(np.mean(last28)) if len(last28) else np.nan,
        float(np.std(last28, ddof=1)) if len(last28) > 1 else np.nan,
        float(np.mean(last28 > 0)) if len(last28) else np.nan,
    ]
    return np.asarray(lags + rolling, dtype=float)


def build_training_matrix(data, known_features, end_day):
    """Create supervised rows without target features from the current/future day."""
    rows = []
    targets = []
    for _, group in data.groupby("item_id", sort=True):
        indices = group.index.to_numpy()
        days = group["day"].to_numpy()
        sales = group["sales"].to_numpy(dtype=float)
        for position, row_index in enumerate(indices):
            if days[position] > end_day:
                break
            if position < 28:
                continue
            target_features = _target_feature_array(sales[:position])
            rows.append(
                np.concatenate(
                    (target_features, known_features.iloc[row_index].to_numpy(dtype=float))
                )
            )
            targets.append(sales[position])
    return np.asarray(rows, dtype=np.float32), np.asarray(targets, dtype=np.float32)


def make_model(objective, n_estimators, random_state=42, alpha=None, n_jobs=2):
    """Construct a deterministic LightGBM regressor."""
    params = {
        "objective": objective,
        "n_estimators": int(n_estimators),
        "learning_rate": 0.05,
        "num_leaves": 15,
        "max_depth": -1,
        "min_child_samples": 20,
        "subsample": 0.9,
        "subsample_freq": 1,
        "colsample_bytree": 0.9,
        "reg_lambda": 1.0,
        "random_state": random_state,
        "n_jobs": n_jobs,
        "verbosity": -1,
    }
    if objective == "tweedie":
        params["tweedie_variance_power"] = 1.1
    if objective == "quantile":
        params["alpha"] = float(alpha)
    return lgb.LGBMRegressor(**params)


def recursive_forecast(data, model, origin_day, known_features=None, encoder=None, horizon=HORIZON):
    """Roll out forecasts recursively; target values after origin_day are never inputs."""
    if known_features is None:
        if encoder is None:
            encoder = fit_encoder(data)
        known_features = build_known_features(data, encoder)
    history = {
        item: group.loc[group["day"] <= origin_day, "sales"].to_numpy(dtype=float).tolist()
        for item, group in data.groupby("item_id", sort=True)
    }
    forecasts = []
    day_rows = data.loc[data["day"].between(origin_day + 1, origin_day + horizon)]
    for day, group in day_rows.groupby("day", sort=True):
        group = group.sort_values("item_id")
        matrix = []
        for row_index, row in group.iterrows():
            matrix.append(
                np.concatenate(
                    (
                        _target_feature_array(history[row["item_id"]]),
                        known_features.iloc[row_index].to_numpy(dtype=float),
                    )
                )
            )
        values = np.maximum(0.0, np.asarray(model.predict(np.asarray(matrix, dtype=np.float32))))
        for (_, row), prediction in zip(group.iterrows(), values):
            history[row["item_id"]].append(float(prediction))
            forecasts.append(
                {
                    "item_id": row["item_id"],
                    "dept_id": row["dept_id"],
                    "d": row["d"],
                    "date": row["date"],
                    "y_pred": float(prediction),
                }
            )
    result = pd.DataFrame(forecasts)
    if len(result) != data["item_id"].nunique() * horizon:
        raise ValueError("Recursive rollout did not produce the full requested horizon.")
    return result


def enforce_quantile_order(p10, p50, p90):
    """Clip quantiles and enforce non-crossing intervals."""
    low = np.maximum(0.0, np.asarray(p10, dtype=float))
    median = np.maximum(low, np.maximum(0.0, np.asarray(p50, dtype=float)))
    high = np.maximum(median, np.maximum(0.0, np.asarray(p90, dtype=float)))
    return low, median, high


def attach_targets(predictions, data, split, model_name):
    """Attach actuals only after recursive inference has completed."""
    actuals = data.loc[
        data["day"].gt(TRAIN_END if split == "val" else VAL_END),
        ["item_id", "dept_id", "d", "date", "sales"],
    ].rename(columns={"sales": "y_true"})
    result = predictions.merge(
        actuals, on=["item_id", "dept_id", "d", "date"], how="left", validate="one_to_one"
    )
    result["split"] = split
    result["model_name"] = model_name
    return result[FORECAST_COLUMNS]


def reconcile_forecasts(item_forecasts):
    """Sum bottom-level forecasts and intervals to departments and CA_1."""
    records = []
    group_columns = ["split", "model_name", "d", "date"]
    values = ["y_true", "y_pred", "p10", "p50", "p90"]
    for keys, group in item_forecasts.groupby(group_columns, sort=True):
        split, model_name, day, date = keys
        dept = group.groupby("dept_id", sort=True)[values].sum()
        for dept_id, row in dept.iterrows():
            records.append(
                {
                    "level": "dept",
                    "series_id": dept_id,
                    "d": day,
                    "date": date,
                    "split": split,
                    "model_name": model_name,
                    **row.to_dict(),
                }
            )
        store = group[values].sum()
        records.append(
            {
                "level": "store",
                "series_id": "CA_1",
                "d": day,
                "date": date,
                "split": split,
                "model_name": model_name,
                **store.to_dict(),
            }
        )
    result = pd.DataFrame(records, columns=RECONCILED_COLUMNS)
    return result


def calculate_metrics(y_true, y_pred, p10, p90, denominator):
    """Compute point accuracy and interval coverage for one series."""
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    low = np.asarray(p10, dtype=float)
    high = np.asarray(p90, dtype=float)
    errors = actual - predicted
    if denominator <= 0 or not np.isfinite(denominator):
        raise ValueError("RMSSE requires a positive finite train-only denominator.")
    return {
        "rmse": float(np.sqrt(np.mean(np.square(errors)))),
        "mae": float(np.mean(np.abs(errors))),
        "rmsse": float(np.sqrt(np.mean(np.square(errors)) / denominator)),
        "coverage_p90": float(np.mean(actual <= high)),
        "coverage_80_pi": float(np.mean((actual >= low) & (actual <= high))),
    }


def build_train_denominators(data):
    """Compute item, department, and store RMSSE scales from d_1..d_1885 only."""
    train = data.loc[data["day"] <= TRAIN_END]
    scales = {}
    for item, group in train.groupby("item_id", sort=True):
        scales[("item", item)] = float(np.mean(np.diff(group["sales"].to_numpy(dtype=float)) ** 2))
    dept_daily = train.groupby(["dept_id", "day"], sort=True)["sales"].sum()
    for dept in train["dept_id"].unique():
        values = dept_daily.loc[dept].to_numpy(dtype=float)
        scales[("dept", dept)] = float(np.mean(np.diff(values) ** 2))
    store_daily = train.groupby("day", sort=True)["sales"].sum().to_numpy(dtype=float)
    scales[("store", "CA_1")] = float(np.mean(np.diff(store_daily) ** 2))
    return scales


def build_metric_tables(item_forecasts, reconciled, scales):
    """Return split/model summaries and per-item metrics."""
    summary_rows = []
    item_rows = []
    for (split, model_name), group in item_forecasts.groupby(
        ["split", "model_name"], sort=True
    ):
        per_item = []
        for item_id, item_group in group.groupby("item_id", sort=True):
            metrics = calculate_metrics(
                item_group["y_true"],
                item_group["y_pred"],
                item_group["p10"],
                item_group["p90"],
                scales[("item", item_id)],
            )
            per_item.append(metrics)
            item_rows.append(
                {
                    "split": split,
                    "model_name": model_name,
                    "item_id": item_id,
                    "n": len(item_group),
                    **metrics,
                }
            )
        pooled = {
            "rmse": float(np.sqrt(np.mean((group["y_true"] - group["y_pred"]) ** 2))),
            "mae": float(np.mean(np.abs(group["y_true"] - group["y_pred"]))),
            "rmsse": float(np.mean([row["rmsse"] for row in per_item])),
            "coverage_p90": float(np.mean(group["y_true"] <= group["p90"])),
            "coverage_80_pi": float(
                np.mean((group["y_true"] >= group["p10"]) & (group["y_true"] <= group["p90"]))
            ),
        }
        summary_rows.append(
            {
                "split": split,
                "model_name": model_name,
                "level": "item_pooled",
                "series_id": "all_items",
                "n": len(group),
                **pooled,
            }
        )
        reconciled_group = reconciled.loc[
            (reconciled["split"] == split) & (reconciled["model_name"] == model_name)
        ]
        for (level, series_id), series in reconciled_group.groupby(
            ["level", "series_id"], sort=True
        ):
            metrics = calculate_metrics(
                series["y_true"],
                series["y_pred"],
                series["p10"],
                series["p90"],
                scales[(level, series_id)],
            )
            summary_rows.append(
                {
                    "split": split,
                    "model_name": model_name,
                    "level": level,
                    "series_id": series_id,
                    "n": len(series),
                    **metrics,
                }
            )
    return pd.DataFrame(summary_rows), pd.DataFrame(item_rows)


def _quantiles_for_origin(data, known, encoder, X, y, n_estimators, origin_day, n_jobs):
    matrix, target = X, y
    quantile_forecasts = {}
    for alpha, label in ((0.10, "p10"), (0.50, "p50"), (0.90, "p90")):
        model = make_model("quantile", n_estimators, alpha=alpha, n_jobs=n_jobs)
        model.fit(matrix, target)
        quantile_forecasts[label] = recursive_forecast(
            data, model, origin_day, known_features=known, encoder=encoder
        )
    aligned = quantile_forecasts["p10"][["item_id", "d", "y_pred"]].rename(
        columns={"y_pred": "p10"}
    )
    for label in ("p50", "p90"):
        aligned = aligned.merge(
            quantile_forecasts[label][["item_id", "d", "y_pred"]].rename(
                columns={"y_pred": label}
            ),
            on=["item_id", "d"],
            validate="one_to_one",
        )
    low, median, high = enforce_quantile_order(aligned["p10"], aligned["p50"], aligned["p90"])
    aligned["p10"], aligned["p50"], aligned["p90"] = low, median, high
    return aligned


def run_pipeline(
    input_path=INPUT,
    output_dir=OUT,
    iteration_candidates=ITERATION_CANDIDATES,
    n_jobs=2,
):
    """Tune on validation, refit frozen settings on train+validation, and evaluate test once."""
    data = load_data(input_path)
    encoder = fit_encoder(data)
    known = build_known_features(data, encoder)
    train_x, train_y = build_training_matrix(data, known, TRAIN_END)
    scales = build_train_denominators(data)

    candidate_models = {}
    validation_predictions = {}
    candidate_scores = []
    for objective in POINT_OBJECTIVES:
        for n_estimators in iteration_candidates:
            model_name = f"{objective}_n{n_estimators}"
            model = make_model(objective, n_estimators, n_jobs=n_jobs)
            model.fit(train_x, train_y)
            prediction = recursive_forecast(
                data, model, TRAIN_END, known_features=known, encoder=encoder
            )
            candidate_models[model_name] = (objective, int(n_estimators))
            validation_predictions[model_name] = prediction
            candidate_scores.append((model_name, prediction))

    selected_name = min(
        candidate_scores,
        key=lambda pair: (
            np.mean(
                [
                    calculate_metrics(
                        data.loc[
                            (data["item_id"] == item)
                            & data["day"].between(TRAIN_END + 1, VAL_END),
                            "sales",
                        ],
                        pred.loc[pred["item_id"] == item, "y_pred"],
                        np.zeros(HORIZON),
                        np.full(HORIZON, np.inf),
                        scales[("item", item)],
                    )["rmsse"]
                    for item in sorted(data["item_id"].unique())
                    for pred_name, pred in [pair]
                ]
            ),
            pair[0],
        ),
    )[0]
    selected_objective, selected_iterations = candidate_models[selected_name]

    val_x, val_y = build_training_matrix(data, known, VAL_END)
    val_quantiles = _quantiles_for_origin(
        data,
        known,
        encoder,
        train_x,
        train_y,
        selected_iterations,
        TRAIN_END,
        n_jobs,
    )
    val_parts = []
    for model_name, prediction in validation_predictions.items():
        combined = prediction.merge(
            val_quantiles, on=["item_id", "d"], validate="one_to_one"
        )
        combined = attach_targets(combined, data, "val", model_name)
        val_parts.append(combined)
    val_forecasts = pd.concat(val_parts, ignore_index=True)

    test_point = make_model(selected_objective, selected_iterations, n_jobs=n_jobs)
    test_point.fit(val_x, val_y)
    test_prediction = recursive_forecast(
        data, test_point, VAL_END, known_features=known, encoder=encoder
    )
    test_quantiles = _quantiles_for_origin(
        data, known, encoder, val_x, val_y, selected_iterations, VAL_END, n_jobs
    )
    test_combined = test_prediction.merge(
        test_quantiles, on=["item_id", "d"], validate="one_to_one"
    )
    test_forecasts = attach_targets(test_combined, data, "test", selected_name)

    reconciled = pd.concat(
        [reconcile_forecasts(val_forecasts), reconcile_forecasts(test_forecasts)],
        ignore_index=True,
    )
    val_metrics, val_items = build_metric_tables(
        val_forecasts, reconciled.loc[reconciled["split"] == "val"], scales
    )
    test_metrics, test_items = build_metric_tables(
        test_forecasts, reconciled.loc[reconciled["split"] == "test"], scales
    )
    item_metrics = pd.concat([val_items, test_items], ignore_index=True)

    val_summary = val_metrics.loc[val_metrics["level"] == "item_pooled"].copy()
    test_summary = test_metrics.loc[test_metrics["level"] == "item_pooled"].copy()
    comparison = val_summary.rename(
        columns={
            "rmse": "val_rmse",
            "mae": "val_mae",
            "rmsse": "val_rmsse",
            "coverage_p90": "val_coverage_p90",
            "coverage_80_pi": "val_coverage_80_pi",
        }
    )
    comparison["selected_for_test"] = comparison["model_name"].eq(selected_name)
    comparison = comparison.merge(
        test_summary[
            ["model_name", "rmse", "mae", "rmsse", "coverage_p90", "coverage_80_pi"]
        ].rename(
            columns={
                "rmse": "test_rmse",
                "mae": "test_mae",
                "rmsse": "test_rmsse",
                "coverage_p90": "test_coverage_p90",
                "coverage_80_pi": "test_coverage_80_pi",
            }
        ),
        on="model_name",
        how="left",
        validate="one_to_one",
    )
    comparison["selected_objective"] = selected_objective
    comparison["selected_n_estimators"] = selected_iterations

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    val_forecasts.to_csv(output_dir / ARTIFACT_NAMES[0], index=False)
    test_forecasts.to_csv(output_dir / ARTIFACT_NAMES[1], index=False)
    reconciled.to_csv(output_dir / ARTIFACT_NAMES[2], index=False)
    val_metrics.to_csv(output_dir / ARTIFACT_NAMES[3], index=False)
    test_metrics.to_csv(output_dir / ARTIFACT_NAMES[4], index=False)
    item_metrics.to_csv(output_dir / ARTIFACT_NAMES[5], index=False)
    comparison.to_csv(output_dir / ARTIFACT_NAMES[6], index=False)
    return {
        "val_forecasts": val_forecasts,
        "test_forecasts": test_forecasts,
        "reconciled_forecasts": reconciled,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "item_metrics": item_metrics,
        "comparison": comparison,
        "selected_model": selected_name,
    }
