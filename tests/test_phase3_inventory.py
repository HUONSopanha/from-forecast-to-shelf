"""Phase 3 inventory optimization, leakage, metric, dashboard and boundary tests."""

from __future__ import annotations

import inspect
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.phase3_dashboard import build_dashboard
from src.phase3_inventory import (
    B,
    CONFIG,
    DASHBOARD_DIR,
    DISCLAIMER,
    H,
    HORIZON,
    K,
    L,
    POLICIES,
    R,
    R as REVIEW_PERIOD,
    TABLES_DIR,
    TEST_START_DAY,
    aggregate_metrics,
    compute_order_qty,
    compute_order_up_to,
    compute_rop,
    compute_safety_stock,
    horizon_safe_index,
    horizon_safe_window,
    load_inputs,
    policy_decision,
    simulate_all,
)

ASSUMPTIONS_JSON = TABLES_DIR / "phase3_assumptions.json"
POLICY_CSV = TABLES_DIR / "phase3_policy_summary.csv"
ITEM_CSV = TABLES_DIR / "phase3_item_summary.csv"
DAILY_CSV = TABLES_DIR / "phase3_daily_simulation.csv"

DECISION_COLS = ["safety_stock", "rop", "order_up_to", "order_qty"]


@pytest.fixture(scope="module")
def outputs():
    return {
        "daily": pd.read_csv(DAILY_CSV),
        "item": pd.read_csv(ITEM_CSV),
        "policy": pd.read_csv(POLICY_CSV),
        "assumptions": json.loads(ASSUMPTIONS_JSON.read_text(encoding="utf-8")),
        "dashboard_data": json.loads((DASHBOARD_DIR / "dashboard_data.json").read_text(encoding="utf-8")),
        "html": (DASHBOARD_DIR / "index.html").read_text(encoding="utf-8"),
    }


def test_formula_unit_tests():
    p50 = np.full(L, 10.0)
    p90 = np.full(L, 14.0)
    ss = compute_safety_stock(p50, p90)
    expected_ss = math.sqrt(L * 16.0)
    assert ss == pytest.approx(4.0 * math.sqrt(3.0), abs=1e-12)
    assert ss == pytest.approx(expected_ss, abs=1e-12)

    rop = compute_rop(p50, ss)
    assert rop == pytest.approx(30.0 + 4.0 * math.sqrt(3.0), abs=1e-12)

    order_up_to = compute_order_up_to(np.full(L + R, 10.0), ss)
    assert order_up_to == pytest.approx(40.0 + 4.0 * math.sqrt(3.0), abs=1e-12)

    assert compute_order_qty(rop, rop, order_up_to) == math.ceil(order_up_to - rop)
    assert compute_order_qty(rop + 0.01, rop, order_up_to) == 0
    assert compute_order_qty(rop - 5.0, rop, order_up_to) == math.ceil(order_up_to - (rop - 5.0))
    assert isinstance(compute_order_qty(rop, rop, order_up_to), int)


def test_l1_reduces_rop_to_p90_no_double_counting():
    cfg = dict(CONFIG, L=1, R=1)
    p50 = np.array([10.0, 11.0])
    p90 = np.array([14.0, 15.5])
    decision = policy_decision(0.0, 0.0, {"p50": p50, "p90": p90}, 0, cfg)
    assert decision["safety_stock"] == pytest.approx(4.0, abs=1e-12)
    assert decision["rop"] == pytest.approx(14.0, abs=1e-12)
    assert decision["rop"] == pytest.approx(p90[0], abs=1e-12)
    assert decision["order_up_to"] == pytest.approx(10.0 + 11.0 + 4.0, abs=1e-12)
    assert decision["order_qty"] == math.ceil(decision["order_up_to"])


def test_horizon_safe_wrap():
    assert horizon_safe_index(0) == 0
    assert horizon_safe_index(27) == 27
    assert [horizon_safe_index(u) for u in range(28, 35)] == list(range(21, 28))
    assert horizon_safe_window(26, 4) == [26, 27, 21, 22]
    assert horizon_safe_window(27, 4) == [27, 21, 22, 23]


def test_non_negative_integer_invariants(outputs):
    daily = outputs["daily"]
    assert len(daily) == 4200
    assert set(daily["policy"]) == set(POLICIES)
    for policy in POLICIES:
        assert len(daily[daily["policy"] == policy]) == 1400
    assert daily["item_id"].nunique() == 50
    assert daily["d"].nunique() == HORIZON
    assert daily["d"].min() == TEST_START_DAY

    numeric = daily.select_dtypes(include=[np.number])
    assert not numeric.isna().any().any()
    assert np.isfinite(numeric.to_numpy(dtype=float)).all()
    assert (daily["order_qty"] >= 0).all()
    assert (daily["order_qty"] == np.floor(daily["order_qty"])).all()
    assert (daily["end_on_hand"] >= 0).all()
    assert (daily["sold_qty"] >= 0).all()
    assert (daily["lost_sales"] >= 0).all()
    assert (daily["starting_stock"] == np.ceil(L * daily["hist_mean_daily_sales"])).all()


def _corrupted_forecasts(k: int):
    hist, meta, lgbm, classical, _ = load_inputs()
    frames = {}
    for key, frame in (("lightgbm_tweedie_n250", lgbm), ("classical_best_per_item", classical)):
        bad = frame.copy()
        t = bad["d"].str.split("_").str[1].astype(int) - 1914
        bad.loc[t >= k, "y_true"] = 99999.0
        frames[key] = bad
    frames["naive_trailing_mean"] = frames["lightgbm_tweedie_n250"]
    return hist, meta, frames


def test_no_future_access_demand_invariance():
    _, _, baseline_frames = _corrupted_forecasts(HORIZON + 1)
    hist, meta, _, _, _ = load_inputs()
    baseline = simulate_all(hist, meta, baseline_frames)

    for k in (0, 1, 7, 14, 27):
        h2, m2, frames = _corrupted_forecasts(k)
        corrupted = simulate_all(h2, m2, frames)
        assert corrupted["starting_stock"].equals(baseline["starting_stock"])
        base_dec = baseline[baseline["t"] <= k][DECISION_COLS]
        corr_dec = corrupted[corrupted["t"] <= k][DECISION_COLS]
        pd.testing.assert_frame_equal(base_dec, corr_dec, check_exact=True)
        assert (corrupted.loc[corrupted["t"] == 0, "order_qty"] ==
                baseline.loc[baseline["t"] == 0, "order_qty"]).all()


def test_decision_function_signature_isolation():
    params = list(inspect.signature(policy_decision).parameters)
    assert params == ["on_hand", "on_order", "forecast", "t", "config"]
    assert "y_true" not in params
    forecast = {"p50": np.array([10.0, 10.0, 10.0, 10.0]),
                "p90": np.array([14.0, 14.0, 14.0, 14.0])}
    clean = policy_decision(30.0, 0.0, forecast, 0, CONFIG)
    with_leak_attempt = policy_decision(30.0, 0.0, dict(forecast, y_true=np.array([99999.0] * 4)), 0, CONFIG)
    assert clean == with_leak_attempt


def _recompute_from_daily(daily: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    recs = []
    for k, g in daily.groupby(keys, sort=True):
        kt = k if isinstance(k, tuple) else (k,)
        total_demand = g["actual_demand"].sum()
        rec = dict(zip(keys, kt))
        rec.update({
            "stockout_rate": g["stockout_flag"].sum() / len(g),
            "fill_rate": g["sold_qty"].sum() / total_demand if total_demand > 0 else 1.0,
            "ending_on_hand": g.loc[g["t"] == HORIZON - 1, "end_on_hand"].sum(),
            "ending_on_order": g.loc[g["t"] + L > HORIZON - 1, "order_qty"].sum(),
            "avg_daily_on_hand": g["end_on_hand"].mean(),
            "holding_cost": g["holding_cost"].sum(),
            "stockout_cost": g["stockout_cost"].sum(),
            "order_cost": g["order_cost"].sum(),
            "total_cost": g["total_cost"].sum(),
        })
        recs.append(rec)
    return pd.DataFrame.from_records(recs).sort_values(keys).reset_index(drop=True)


def test_independent_metric_recomputation(outputs):
    daily = outputs["daily"]

    assert np.allclose(
        daily["start_on_hand"] + daily["arrival_qty"] - daily["sold_qty"],
        daily["end_on_hand"], atol=1e-9,
    )
    assert np.allclose(daily["sold_qty"] + daily["lost_sales"], daily["actual_demand"], atol=1e-9)
    assert np.allclose(
        daily["holding_cost"] + daily["stockout_cost"] + daily["order_cost"],
        daily["total_cost"], atol=1e-9,
    )
    assert np.allclose(daily["holding_cost"], H * daily["end_on_hand"], atol=1e-9)
    assert np.allclose(daily["stockout_cost"], B * daily["lost_sales"], atol=1e-9)
    assert np.allclose(daily["order_cost"], np.where(daily["order_qty"] > 0, K, 0.0), atol=1e-9)
    assert (daily["stockout_flag"] == (daily["lost_sales"] > 0).astype(int)).all()

    metrics = ["stockout_rate", "fill_rate", "ending_on_hand", "holding_cost",
               "stockout_cost", "order_cost", "total_cost"]

    recomputed_item = _recompute_from_daily(daily, ["policy", "item_id"])
    got_item = outputs["item"].sort_values(["policy", "item_id"]).reset_index(drop=True)
    assert len(got_item) == 150
    for m in metrics:
        assert np.allclose(got_item[m], recomputed_item[m], atol=1e-9)

    recomputed_policy = _recompute_from_daily(daily, ["policy"])
    got_policy = outputs["policy"].sort_values(["policy"]).reset_index(drop=True)
    assert len(got_policy) == 3
    assert set(got_policy["policy"]) == set(POLICIES)
    for m in metrics:
        assert np.allclose(got_policy[m], recomputed_policy[m], atol=1e-9)


def test_dashboard_data_match_and_assumptions_visibility(outputs):
    html_path = DASHBOARD_DIR / "index.html"
    data_path = DASHBOARD_DIR / "dashboard_data.json"
    assert html_path.exists() and html_path.stat().st_size > 1000
    assert data_path.exists() and data_path.stat().st_size > 1000

    dd = outputs["dashboard_data"]
    assert len(dd["portfolio_summary"]) == 3
    assert len(dd["item_summaries"]) == 150
    assert len(dd["daily_series"]) == 4200

    for name, key in (("policy", "portfolio_summary"), ("item", "item_summaries"), ("daily", "daily_series")):
        df_csv = outputs[name]
        df_json = pd.DataFrame(dd[key])
        assert len(df_csv) == len(df_json)
        for col in df_csv.columns:
            if pd.api.types.is_numeric_dtype(df_csv[col]):
                assert np.allclose(df_csv[col].to_numpy(dtype=float),
                                   df_json[col].to_numpy(dtype=float), atol=1e-9)
            else:
                assert list(df_csv[col].astype(str)) == list(df_json[col].astype(str))

    for artifact in (outputs["assumptions"], dd, outputs["html"]):
        text = json.dumps(artifact) if isinstance(artifact, dict) else artifact
        assert "NO real" in text
        assert "synthetic" in text.lower()
    assert "L=3" in outputs["html"] or '"lead_time_L": 3' in outputs["html"]
    assert "$0.05" in outputs["html"] and "$1.50" in outputs["html"] and "$5.00" in outputs["html"]
    assert "p90(utilde) - p50(utilde)" in outputs["html"]


def test_boundary_and_security_checks(outputs):
    root = Path(__file__).resolve().parents[1]
    assert not list(root.rglob("*phase4*"))
    html = outputs["html"]
    assert "http://" not in html and "https://" not in html
    assert "cdn." not in html.lower()

    created = [root / "src" / "phase3_inventory.py", root / "src" / "phase3_dashboard.py",
               root / "run_phase3_inventory.py", root / "tests" / "test_phase3_inventory.py"]
    earliest_p3 = min(p.stat().st_mtime for p in created)
    protected = [
        "src/phase1_data.py", "src/phase1_eda.py", "src/phase2_classical.py",
        "src/phase2_lightgbm.py", "run_phase1.py", "run_phase2_classical.py",
        "run_phase2_lightgbm.py", "tests/test_phase1.py", "tests/test_phase2_classical.py",
        "tests/test_phase2_lightgbm.py", "requirements.txt",
        "data/processed/m5_ca1_foods_top50_clean.csv", "data/processed/split_summary.json",
        "reports/tables/phase2_model_comparison.csv",
        "reports/tables/phase2_lightgbm_test_forecasts.csv",
        "reports/tables/phase2_classical_test_forecasts.csv",
    ]
    for rel in protected:
        p = root / rel
        assert p.exists(), rel
        assert p.stat().st_mtime <= earliest_p3 + 1.0, f"Protected file modified: {rel}"

    secret_pat = re.compile(r"(api[_-]?key|password|secret[_-]?key|access[_-]?token)\s*[:=]\s*\S+", re.I)
    for p in [root / "src/phase3_inventory.py", root / "src/phase3_dashboard.py",
              root / "run_phase3_inventory.py", DASHBOARD_DIR / "index.html", ASSUMPTIONS_JSON]:
        assert not secret_pat.search(p.read_text(encoding="utf-8")), str(p)

    assert outputs["assumptions"]["synthetic_assumptions"] is True
    assert outputs["assumptions"]["lead_time_L"] == L == 3
    assert outputs["assumptions"]["review_period_R"] == REVIEW_PERIOD == 1
    assert outputs["assumptions"]["holding_cost_h_per_unit_day"] == H == 0.05
    assert outputs["assumptions"]["stockout_penalty_b_per_unit_lost"] == B == 1.50
    assert outputs["assumptions"]["fixed_order_cost_K_per_order"] == K == 5.00
