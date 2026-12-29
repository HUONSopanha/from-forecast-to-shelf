"""Acceptance tests for the Phase 2 LightGBM forecasting artifacts."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import phase2_lightgbm as phase2


TABLES = ROOT / "reports" / "tables"


class LagBasedEstimator:
    """Small deterministic estimator for testing recursive feature isolation."""

    def predict(self, matrix):
        lag_7 = matrix[:, phase2.FEATURE_COLUMNS.index("lag_7")]
        mean_7 = matrix[:, phase2.FEATURE_COLUMNS.index("rolling_mean_7")]
        return 0.2 * lag_7 + 0.8 * mean_7


@pytest.fixture(scope="module")
def artifacts():
    if not all((TABLES / name).exists() for name in phase2.ARTIFACT_NAMES):
        phase2.run_pipeline()
    result = {}
    for name in phase2.ARTIFACT_NAMES:
        parse_dates = ["date"] if "forecasts.csv" in name else None
        result[name] = pd.read_csv(TABLES / name, parse_dates=parse_dates)
    return result


def test_approved_split_dates_counts_and_forecast_counts(artifacts):
    data = phase2.load_data()
    phase2.validate_splits(data)
    assert data.loc[data.day.between(1, 1885), "date"].min() == pd.Timestamp("2011-01-29")
    assert data.loc[data.day.between(1, 1885), "date"].max() == pd.Timestamp("2016-03-27")
    assert data.loc[data.day.between(1886, 1913), "date"].min() == pd.Timestamp("2016-03-28")
    assert data.loc[data.day.between(1886, 1913), "date"].max() == pd.Timestamp("2016-04-24")
    assert data.loc[data.day.between(1914, 1941), "date"].min() == pd.Timestamp("2016-04-25")
    assert data.loc[data.day.between(1914, 1941), "date"].max() == pd.Timestamp("2016-05-22")
    val = artifacts["phase2_lightgbm_val_forecasts.csv"]
    test = artifacts["phase2_lightgbm_test_forecasts.csv"]
    assert len(val) == val.model_name.nunique() * 1400
    assert len(test) == 1400
    assert val.groupby("model_name").size().eq(1400).all()


@pytest.mark.parametrize("origin", [1885, 1913])
def test_future_sales_corruption_does_not_change_recursive_predictions(origin):
    data = phase2.load_data()
    encoder = phase2.fit_encoder(data)
    known = phase2.build_known_features(data, encoder)
    original = phase2.recursive_forecast(
        data, LagBasedEstimator(), origin, known_features=known, encoder=encoder
    )
    corrupted = data.copy()
    corrupted.loc[corrupted.day > origin, "sales"] = -999999.0
    masked = phase2.recursive_forecast(
        corrupted, LagBasedEstimator(), origin, known_features=known, encoder=encoder
    )
    columns = ["item_id", "d", "y_pred"]
    pd.testing.assert_frame_equal(
        original[columns].reset_index(drop=True),
        masked[columns].reset_index(drop=True),
        check_exact=True,
    )


def test_bottom_up_reconciliation_sums_exactly(artifacts):
    item = pd.concat(
        [
            artifacts["phase2_lightgbm_val_forecasts.csv"],
            artifacts["phase2_lightgbm_test_forecasts.csv"],
        ],
        ignore_index=True,
    )
    reconciled = artifacts["phase2_lightgbm_reconciled_forecasts.csv"]
    numeric = ["y_true", "y_pred", "p10", "p50", "p90"]
    for keys, group in item.groupby(["split", "model_name", "d"], sort=False):
        split, model_name, day = keys
        rec = reconciled.loc[
            (reconciled.split == split)
            & (reconciled.model_name == model_name)
            & (reconciled.d == day)
        ]
        for dept, dept_group in group.groupby("dept_id"):
            row = rec.loc[(rec.level == "dept") & (rec.series_id == dept)].iloc[0]
            np.testing.assert_allclose(row[numeric].to_numpy(float), dept_group[numeric].sum().to_numpy(float), atol=1e-6)
        store = rec.loc[(rec.level == "store") & (rec.series_id == "CA_1")].iloc[0]
        np.testing.assert_allclose(store[numeric].to_numpy(float), group[numeric].sum().to_numpy(float), atol=1e-6)


def test_metrics_recompute_from_forecasts_and_train_only_scales(artifacts):
    data = phase2.load_data()
    scales = phase2.build_train_denominators(data)
    reconciled = artifacts["phase2_lightgbm_reconciled_forecasts.csv"]
    for split, forecast_name, metrics_name in (
        ("val", "phase2_lightgbm_val_forecasts.csv", "phase2_lightgbm_val_metrics.csv"),
        ("test", "phase2_lightgbm_test_forecasts.csv", "phase2_lightgbm_test_metrics.csv"),
    ):
        forecasts = artifacts[forecast_name]
        summaries = artifacts[metrics_name]
        for model_name, group in forecasts.groupby("model_name"):
            per_item = [
                phase2.calculate_metrics(
                    item.y_true,
                    item.y_pred,
                    item.p10,
                    item.p90,
                    scales[("item", item_id)],
                )
                for item_id, item in group.groupby("item_id")
            ]
            for _, summary in summaries.loc[
                (summaries.split == split) & (summaries.model_name == model_name)
            ].iterrows():
                if summary.level == "item_pooled":
                    expected = {
                        "rmse": np.sqrt(np.mean((group.y_true - group.y_pred) ** 2)),
                        "mae": np.mean(np.abs(group.y_true - group.y_pred)),
                        "rmsse": np.mean([item["rmsse"] for item in per_item]),
                        "coverage_p90": np.mean(group.y_true <= group.p90),
                        "coverage_80_pi": np.mean(
                            (group.y_true >= group.p10) & (group.y_true <= group.p90)
                        ),
                    }
                else:
                    series = reconciled.loc[
                        (reconciled.split == split)
                        & (reconciled.model_name == model_name)
                        & (reconciled.level == summary.level)
                        & (reconciled.series_id == summary.series_id)
                    ]
                    expected = phase2.calculate_metrics(
                        series.y_true,
                        series.y_pred,
                        series.p10,
                        series.p90,
                        scales[(summary.level, summary.series_id)],
                    )
                for metric, value in expected.items():
                    assert summary[metric] == pytest.approx(value)


def test_forecast_outputs_are_finite_nonnegative_and_ordered(artifacts):
    for filename in (
        "phase2_lightgbm_val_forecasts.csv",
        "phase2_lightgbm_test_forecasts.csv",
        "phase2_lightgbm_reconciled_forecasts.csv",
    ):
        frame = artifacts[filename]
        numeric = frame[["y_true", "y_pred", "p10", "p50", "p90"]].to_numpy(dtype=float)
        assert np.isfinite(numeric).all()
        assert (frame[["y_pred", "p10", "p50", "p90"]] >= 0).all().all()
        assert (frame.p10 <= frame.p50).all()
        assert (frame.p50 <= frame.p90).all()


def test_all_required_csv_outputs_exist(artifacts):
    assert set(phase2.ARTIFACT_NAMES).issubset(artifacts)
    for name in phase2.ARTIFACT_NAMES:
        assert (TABLES / name).is_file()
