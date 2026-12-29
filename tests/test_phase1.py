"""Regression tests for the Phase 1 data and EDA artifacts."""

import json
import io
import re
import sys
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller, pacf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.phase1_data import SOURCE, TRAIN_DAYS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/processed"
TABLES = ROOT / "reports/tables"
FIGS = ROOT / "reports/figures"
CSV = OUT / "m5_ca1_foods_top50_clean.csv"
PNG_NAMES = [f"{i:02d}_{name}.png" for i, name in enumerate(["aggregate_sales_with_splits", "stl_decomposition_train", "acf_pacf_train", "adf_stationarity_top50", "event_and_snap_effects_train", "price_effects_train"], 1)]
TABLE_NAMES = ["item_summary_top50.csv", "stl_summary.csv", "acf_pacf_summary.csv", "adf_stationarity_results.csv", "event_snap_price_effects.csv", "eda_summary_metrics.json"]


def data():
    return pd.read_csv(CSV, parse_dates=["date"])


def test_artifacts_and_exact_names():
    assert CSV.stat().st_size > 1000
    assert sorted(p.name for p in FIGS.glob("*.png")) == sorted(PNG_NAMES)
    for name in PNG_NAMES:
        content = (FIGS / name).read_bytes()
        assert len(content) > 1024 and content[:8] == b"\x89PNG\r\n\x1a\n"
        with Image.open(io.BytesIO(content)) as image:
            image.verify()
    assert sorted(p.name for p in TABLES.iterdir() if p.name in TABLE_NAMES) == sorted(TABLE_NAMES)


def test_shape_scope_and_splits():
    d = data()
    assert len(d) == 97050 and d.item_id.nunique() == 50
    assert set(d.cat_id) == {"FOODS"} and set(d.store_id) == {"CA_1"}
    assert not d.duplicated(["item_id", "date"]).any()
    assert (d.sales >= 0).all() and set(d.snap_CA.dropna().unique()).issubset({0, 1})
    source = pd.read_csv(SOURCE / "sales_train_evaluation.csv")
    scoped = source[(source.cat_id == "FOODS") & (source.store_id == "CA_1")].copy()
    ranking = scoped.set_index("item_id")[TRAIN_DAYS].sum(axis=1).sort_values(ascending=False, kind="mergesort").head(50).index.tolist()
    assert set(d.item_id.drop_duplicates()) == set(ranking)
    expected = {"train": ("2011-01-29", "2016-03-27", 1885, 94250), "val": ("2016-03-28", "2016-04-24", 28, 1400), "test": ("2016-04-25", "2016-05-22", 28, 1400)}
    for name, values in expected.items():
        subset = d[d.split.eq(name)]
        actual = (subset.date.min().date().isoformat(), subset.date.max().date().isoformat(), subset.date.nunique(), len(subset))
        assert actual == values
    date_sets = [set(d.loc[d.split.eq(name), "date"]) for name in ("train", "val", "test")]
    assert date_sets[0].isdisjoint(date_sets[1])
    assert date_sets[0].isdisjoint(date_sets[2])
    assert date_sets[1].isdisjoint(date_sets[2])
    assert {"date", "wm_yr_wk", "weekday", "wday", "month", "year", "event_name_1", "event_type_1", "event_name_2", "event_type_2", "snap_CA"}.issubset(d.columns)
    assert "snap_TX" not in d.columns and "snap_WI" not in d.columns


def test_source_validation_consistency_and_processed_sales():
    evaluation = pd.read_csv(SOURCE / "sales_train_evaluation.csv")
    validation = pd.read_csv(SOURCE / "sales_train_validation.csv")
    scope = evaluation[(evaluation.cat_id == "FOODS") & (evaluation.store_id == "CA_1")]
    validation_scope = validation[validation.id.isin(scope.id.str.replace("_evaluation", "_validation", regex=False))]
    assert scope.set_index("id")[TRAIN_DAYS + [f"d_{i}" for i in range(1886, 1914)]].sort_index().equals(validation_scope.set_index("id")[TRAIN_DAYS + [f"d_{i}" for i in range(1886, 1914)]].sort_index().rename(index=lambda x: x.replace("_validation", "_evaluation")))
    processed = data()
    expected = scope.set_index("item_id")[TRAIN_DAYS + [f"d_{i}" for i in range(1886, 1942)]].stack().rename("expected").reset_index()
    expected.columns = ["item_id", "d", "expected"]
    got = processed.merge(expected, on=["item_id", "d"])
    assert got.sales.equals(got.expected)
    assert json.loads((OUT / "split_summary.json").read_text())["validation_match"] is True
    prices = pd.read_csv(SOURCE / "sell_prices.csv")
    got_prices = processed[["store_id", "item_id", "wm_yr_wk", "sell_price", "price_available"]].copy()
    expected_prices = got_prices[["store_id", "item_id", "wm_yr_wk"]].merge(prices, on=["store_id", "item_id", "wm_yr_wk"], how="left")["sell_price"]
    assert got_prices["sell_price"].reset_index(drop=True).equals(expected_prices.reset_index(drop=True))
    assert got_prices["sell_price"].isna().astype(int).equals((1 - got_prices["price_available"]).reset_index(drop=True))


def test_eda_content_is_train_only():
    d = data(); train = d[d.split.eq("train")]; aggregate = train.groupby("date").sales.sum()
    item = pd.read_csv(TABLES / "item_summary_top50.csv")
    assert len(item) == 50 and set(item["count"]) == {1885}
    assert item.set_index("item_id")["sum"].equals(train.groupby("item_id").sales.sum().rename("sum"))
    stl = pd.read_csv(TABLES / "stl_summary.csv")
    assert len(stl) == 51 and stl.trend_strength.between(0, 1).all() and stl.seasonal_strength.between(0, 1).all()
    stl_expected = []
    for name, series in [("aggregate", aggregate)] + [(name, g.set_index("date").sales) for name, g in train.groupby("item_id")]:
        result = STL(series.sort_index().asfreq("D", fill_value=0), period=7, robust=True).fit()
        stl_expected.append((name, max(0, 1 - result.resid.var() / (result.trend + result.resid).var()), max(0, 1 - result.resid.var() / (result.seasonal + result.resid).var()), result.resid.std()))
    for name, trend, seasonal, remainder in stl_expected:
        row = stl.set_index("series").loc[name]
        assert row.trend_strength == pytest.approx(trend)
        assert row.seasonal_strength == pytest.approx(seasonal)
        assert row.remainder_std == pytest.approx(remainder)
    ac = pd.read_csv(TABLES / "acf_pacf_summary.csv")
    assert ac.lag.tolist() == [1, 7, 14, 21, 28, 35]
    from statsmodels.tsa.stattools import acf
    values = acf(aggregate, nlags=35, fft=True); pvalues = pacf(aggregate, nlags=35, method="ywm")
    assert ac.acf.tolist() == pytest.approx([values[i] for i in ac.lag])
    assert ac.pacf.tolist() == pytest.approx([pvalues[i] for i in ac.lag])
    adf = pd.read_csv(TABLES / "adf_stationarity_results.csv")
    assert len(adf) == 102 and (adf.stationary_alpha_0_05 == (adf.p_value < 0.05)).all()
    for row in adf.itertuples(index=False):
        series = aggregate if row.series == "aggregate" else train[train.item_id.eq(row.series)].set_index("date").sales
        if row.transform == "first_diff": series = series.diff().dropna()
        elif row.transform == "seasonal_diff": series = series.diff(7).dropna()
        stat, pvalue = adfuller(series, autolag="AIC", result_object=False)[:2]
        assert row.adf_statistic == pytest.approx(stat) and row.p_value == pytest.approx(pvalue)
    metrics = json.loads((TABLES / "eda_summary_metrics.json").read_text())
    assert int(adf.query("series != 'aggregate' and transform == 'raw'").stationary_alpha_0_05.sum()) == metrics["adf_raw_stationary_items"]
    effects = pd.read_csv(TABLES / "event_snap_price_effects.csv")
    for col, label in [("has_event", "event"), ("snap_CA", "snap_CA")]:
        grouped = train.groupby(col).sales.mean()
        assert effects.loc[effects.effect.eq(label), "lift_pct"].iloc[0] == pytest.approx((grouped[1] / grouped[0] - 1) * 100)
    priced = train.dropna(subset=["sell_price"])
    assert effects.loc[effects.effect.eq("price"), "price_sales_correlation"].iloc[0] == pytest.approx(priced.sell_price.corr(priced.sales))


def test_phase_boundary_and_security_scan():
    text_files = {".py", ".md", ".txt", ".csv", ".json", ".log"}
    text = "\n".join(p.read_text(errors="ignore") for base in [ROOT / "src", ROOT / "tests", ROOT / "docs", ROOT / "reports", ROOT / "data"] if base.exists() for p in base.rglob("*") if p.is_file() and p.suffix.lower() in text_files and "__pycache__" not in p.parts) + (ROOT / "run_phase1.py").read_text()
    forbidden = "|".join(["light" + "gbm", "x" + "gboost", "cat" + "boost", "pro" + "phet", "AR" + "IMA", "SAR" + "IMAX", "Exponential" + "Smoothing", "t" + "orch", "k" + "eras", "tensor" + "flow"])
    assert not re.search(forbidden, text, re.I)
    assert not re.search(r"password\s*=|api_key\s*=|secret\s*=|token\s*=", text, re.I)
