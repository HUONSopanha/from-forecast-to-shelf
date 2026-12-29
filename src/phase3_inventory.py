"""Phase 3 inventory optimization for M5 FOODS CA_1 Top 50.

EXPLICIT DISCLOSURE: The M5 dataset contains NO real inventory on-hand levels,
NO supplier lead times, NO open purchase orders, and NO holding/stockout/ordering
cost accounting data. All operational and cost parameters below are explicit,
synthetic fixed defaults chosen for transparent simulation and must never be
presented as real Walmart operational data.

Synthetic fixed defaults:
    L = 3 days (deterministic order-to-shelf lead time)
    R = 1 day (daily periodic review over the 28-day test replay)
    I_{i,0} = ceil(L * trailing 28-day mean val sales (d_1886..d_1913)); strictly pre-test
    O_{i,0} = 0 units (no open in-transit orders)
    Unmet demand = lost sales (no backorders; stock never negative)
    h = $0.05 / unit / day (holding cost on end_on_hand)
    b = $1.50 / unit lost (stockout penalty on lost_sales)
    K = $5.00 / order (fixed cost whenever integer order_qty > 0)

Non-double-counting formulas (p90 - p50 already embeds z_0.90):
    SS(t) = sqrt(sum_{u=t}^{t+L-1} max(0, p90(utilde) - p50(utilde))^2)
    ROP(t) = sum_{u=t}^{t+L-1} p50(utilde) + SS(t)
    S(t) = sum_{u=t}^{t+L+R-1} p50(utilde) + SS(t)
    Q(t) = max(0, ceil(S(t) - IP(t))) if IP(t) <= ROP(t) else 0

Leakage rule: the policy decision helper receives ONLY
(on_hand, on_order, forecast_slice, t, config); y_true is read strictly AFTER
the decision during demand realization.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
CLEAN_CSV = PROJECT / "data" / "processed" / "m5_ca1_foods_top50_clean.csv"
SPLIT_SUMMARY_JSON = PROJECT / "data" / "processed" / "split_summary.json"
LGBM_TEST_CSV = PROJECT / "reports" / "tables" / "phase2_lightgbm_test_forecasts.csv"
CLASSICAL_TEST_CSV = PROJECT / "reports" / "tables" / "phase2_classical_test_forecasts.csv"
MODEL_COMPARISON_CSV = PROJECT / "reports" / "tables" / "phase2_model_comparison.csv"
TABLES_DIR = PROJECT / "reports" / "tables"
DASHBOARD_DIR = PROJECT / "dashboard"

L = 3
R = 1
H = 0.05
B = 1.50
K = 5.00
HORIZON = 28
STARTING_ON_ORDER = 0.0
VAL_START_DAY = "d_1886"
VAL_END_DAY = "d_1913"
TEST_START_DAY = "d_1914"
TEST_END_DAY = "d_1941"

CONFIG = {
    "L": L,
    "R": R,
    "h": H,
    "b": B,
    "K": K,
    "horizon": HORIZON,
    "starting_on_order": STARTING_ON_ORDER,
    "unmet_demand": "lost_sales",
}

POLICIES = ("lightgbm_tweedie_n250", "classical_best_per_item", "naive_trailing_mean")

POLICY_INPUTS = {
    "lightgbm_tweedie_n250": {
        "file": "reports/tables/phase2_lightgbm_test_forecasts.csv",
        "use_uncertainty": True,
    },
    "classical_best_per_item": {
        "file": "reports/tables/phase2_classical_test_forecasts.csv",
        "use_uncertainty": True,
    },
    "naive_trailing_mean": {
        "file": None,
        "use_uncertainty": False,
    },
}

DISCLAIMER = (
    "EXPLICIT DISCLOSURE: M5 contains NO real inventory on-hand levels, NO supplier "
    "lead times, NO open purchase orders, and NO holding/stockout/ordering cost "
    "accounting data. All operational and cost parameters are explicit, synthetic "
    "fixed defaults for transparent simulation and are NOT real Walmart operational data."
)

DAILY_COLUMNS = [
    "policy", "item_id", "dept_id", "t", "d", "date",
    "p10", "p50", "p90", "forecast_y_pred",
    "starting_stock", "hist_mean_daily_sales", "sell_price_ref",
    "safety_stock", "rop", "order_up_to", "inventory_position",
    "start_on_hand", "arrival_qty", "on_order_start", "order_qty",
    "actual_demand", "sold_qty", "lost_sales", "end_on_hand", "stockout_flag",
    "holding_cost", "stockout_cost", "order_cost", "total_cost",
]

ITEM_SUMMARY_COLUMNS = [
    "policy", "item_id", "dept_id", "starting_stock", "hist_mean_daily_sales",
    "sell_price_ref", "n_item_days", "stockout_rate", "fill_rate",
    "ending_on_hand", "ending_on_order", "avg_daily_on_hand",
    "total_demand", "total_sold", "total_lost_sales",
    "total_orders_placed", "total_order_qty",
    "holding_cost", "stockout_cost", "order_cost", "total_cost",
]

POLICY_SUMMARY_COLUMNS = [
    "policy", "n_items", "n_item_days", "stockout_rate", "fill_rate",
    "ending_on_hand", "ending_on_order", "avg_daily_on_hand",
    "total_demand", "total_sold", "total_lost_sales",
    "total_orders_placed", "total_order_qty",
    "holding_cost", "stockout_cost", "order_cost", "total_cost",
]


def day_number(d: str) -> int:
    """Return the integer day suffix of a day label like 'd_1914'."""
    return int(str(d).split("_")[1])


def horizon_safe_index(u: int, horizon: int = HORIZON) -> int:
    """Map lookahead index u into the already-issued 28-day forecast window.

    For u > 27, wrap to the matching weekday of the final week (d_1935..d_1941)
    via 21 + (u % 7), preserving day-of-week seasonality without future data.
    """
    if u <= horizon - 1:
        return u
    return (horizon - 7) + (u % 7)


def horizon_safe_window(t: int, length: int, horizon: int = HORIZON) -> list[int]:
    """Return horizon-safe forecast indices for lookahead days t..t+length-1."""
    return [horizon_safe_index(u, horizon) for u in range(t, t + length)]


def compute_safety_stock(p50_window, p90_window) -> float:
    """SS = sqrt(sum(max(0, p90 - p50)^2)); p90-p50 already embeds z_0.90."""
    p50 = np.asarray(p50_window, dtype=float)
    p90 = np.asarray(p90_window, dtype=float)
    if p50.shape != p90.shape:
        raise ValueError("p50_window and p90_window must have identical shapes")
    spread = np.maximum(0.0, p90 - p50)
    return float(np.sqrt(np.sum(spread ** 2)))


def compute_rop(p50_lead_window, safety_stock: float) -> float:
    """ROP = expected lead-time demand (p50) + single lead-time safety stock."""
    return float(np.sum(np.asarray(p50_lead_window, dtype=float)) + safety_stock)


def compute_order_up_to(p50_protection_window, safety_stock: float) -> float:
    """S = expected demand over L+R (p50) + single lead-time safety stock."""
    return float(np.sum(np.asarray(p50_protection_window, dtype=float)) + safety_stock)


def compute_order_qty(inventory_position: float, rop: float, order_up_to: float) -> int:
    """Integer non-negative order quantity under (s, S) periodic review."""
    if inventory_position <= rop:
        return int(max(0, math.ceil(order_up_to - inventory_position)))
    return 0


def policy_decision(on_hand: float, on_order: float, forecast: dict, t: int, config: dict) -> dict:
    """Leak-free replenishment decision.

    This helper NEVER receives y_true. `forecast` must provide horizon-safe
    `p50` and `p90` arrays of length >= L + R for day t, plus an optional
    `use_uncertainty` flag (False for the naive trailing-mean baseline, SS = 0).
    """
    lead = int(config["L"])
    protection = lead + int(config["R"])
    p50 = np.asarray(forecast["p50"], dtype=float)
    p90 = np.asarray(forecast["p90"], dtype=float)
    if len(p50) < protection or len(p90) < protection:
        raise ValueError("forecast window shorter than L + R")

    if forecast.get("use_uncertainty", True):
        safety_stock = compute_safety_stock(p50[:lead], p90[:lead])
    else:
        safety_stock = 0.0

    rop = compute_rop(p50[:lead], safety_stock)
    order_up_to = compute_order_up_to(p50[:protection], safety_stock)
    inventory_position = float(on_hand) + float(on_order)
    order_qty = compute_order_qty(inventory_position, rop, order_up_to)
    order_cost = float(config["K"]) if order_qty > 0 else 0.0
    return {
        "safety_stock": safety_stock,
        "rop": rop,
        "order_up_to": order_up_to,
        "inventory_position": inventory_position,
        "order_qty": order_qty,
        "order_cost": order_cost,
    }


def load_inputs():
    """Load pre-test history, Phase 2 test forecasts, and split metadata."""
    clean = pd.read_csv(
        CLEAN_CSV,
        usecols=["item_id", "dept_id", "d", "date", "split", "sales", "sell_price"],
    )
    val = clean[clean["split"] == "val"].copy()
    if val["d"].min() != VAL_START_DAY or val["d"].max() != VAL_END_DAY:
        raise ValueError("Unexpected validation day range")
    hist = val.groupby("item_id", as_index=False).agg(
        hist_mean_daily_sales=("sales", "mean"),
        dept_id=("dept_id", "first"),
    )
    hist["starting_stock"] = np.ceil(L * hist["hist_mean_daily_sales"]).astype(int)

    price_ref = clean[clean["d"] == VAL_END_DAY][["item_id", "sell_price"]].rename(
        columns={"sell_price": "sell_price_ref"}
    )
    hist = hist.merge(price_ref, on="item_id", how="left")
    if hist["sell_price_ref"].isna().any():
        raise ValueError("Missing reference sell_price at d_1913")

    test_clean = clean[clean["split"] == "test"].sort_values(["item_id", "d"])
    lgbm = pd.read_csv(LGBM_TEST_CSV).sort_values(["item_id", "d"]).reset_index(drop=True)
    classical = pd.read_csv(CLASSICAL_TEST_CSV).sort_values(["item_id", "d"]).reset_index(drop=True)

    for frame in (lgbm, classical):
        if len(frame) != 1400 or frame["item_id"].nunique() != 50 or frame["d"].nunique() != HORIZON:
            raise ValueError("Unexpected Phase 2 test forecast shape")
        if not np.allclose(frame["y_true"].to_numpy(), test_clean["sales"].to_numpy()):
            raise ValueError("Phase 2 y_true does not match clean test sales")

    meta = hist.set_index("item_id")
    split_summary = json.loads(SPLIT_SUMMARY_JSON.read_text())
    return hist, meta, lgbm, classical, split_summary


def _build_forecast_arrays(policy: str, item_id: str, meta: pd.DataFrame,
                           forecasts: dict[str, pd.DataFrame]):
    """Return 28-day sorted p10/p50/p90/y_pred and y_true arrays for one item."""
    mean = float(meta.at[item_id, "hist_mean_daily_sales"])
    if policy == "naive_trailing_mean":
        flat = np.full(HORIZON, mean, dtype=float)
        ref = forecasts["lightgbm_tweedie_n250"]
        ref_sub = ref[ref["item_id"] == item_id].sort_values("d")
        return {
            "p10": flat.copy(), "p50": flat.copy(), "p90": flat.copy(),
            "y_pred": flat.copy(), "y_true": None,
            "d": ref_sub["d"].tolist(), "date": ref_sub["date"].tolist(),
            "use_uncertainty": False,
        }
    src = forecasts[policy]
    sub = src[src["item_id"] == item_id].sort_values("d")
    if len(sub) != HORIZON:
        raise ValueError(f"Expected {HORIZON} forecast rows for {policy}/{item_id}")
    return {
        "p10": sub["p10"].to_numpy(dtype=float),
        "p50": sub["p50"].to_numpy(dtype=float),
        "p90": sub["p90"].to_numpy(dtype=float),
        "y_pred": sub["y_pred"].to_numpy(dtype=float),
        "y_true": sub["y_true"].to_numpy(dtype=float),
        "d": sub["d"].tolist(),
        "date": sub["date"].tolist(),
        "use_uncertainty": POLICY_INPUTS[policy]["use_uncertainty"],
    }


def simulate_item_policy(policy: str, item_id: str, meta: pd.DataFrame,
                         forecasts: dict[str, pd.DataFrame],
                         config: dict = CONFIG) -> list[dict]:
    """Run the exact leak-free 28-day replay for one item under one policy."""
    arr = _build_forecast_arrays(policy, item_id, meta, forecasts)
    actuals = arr["y_true"]
    if actuals is None:
        actuals = forecasts["lightgbm_tweedie_n250"].loc[
            forecasts["lightgbm_tweedie_n250"]["item_id"] == item_id, "y_true"
        ].to_numpy(dtype=float)

    lead = int(config["L"])
    protection = lead + int(config["R"])
    h = float(config["h"])
    b = float(config["b"])
    starting_stock = int(meta.at[item_id, "starting_stock"])
    hist_mean = float(meta.at[item_id, "hist_mean_daily_sales"])
    sell_price_ref = float(meta.at[item_id, "sell_price_ref"])
    dept_id = str(meta.at[item_id, "dept_id"])

    on_hand = float(starting_stock)
    on_order = float(config["starting_on_order"])
    pipeline: dict[int, float] = {}
    rows: list[dict] = []

    for t in range(HORIZON):
        start_on_hand = on_hand
        arrival_qty = float(pipeline.pop(t, 0.0))
        on_hand += arrival_qty
        on_order -= arrival_qty
        on_order_start = on_order

        idx = horizon_safe_window(t, protection)
        forecast = {
            "p50": arr["p50"][idx],
            "p90": arr["p90"][idx],
            "use_uncertainty": arr["use_uncertainty"],
        }
        decision = policy_decision(on_hand, on_order, forecast, t, config)
        order_qty = decision["order_qty"]
        if order_qty > 0:
            pipeline[t + lead] = pipeline.get(t + lead, 0.0) + order_qty
            on_order += order_qty
        order_cost = decision["order_cost"]

        actual_demand = float(actuals[t])
        sold_qty = min(on_hand, actual_demand)
        lost_sales = max(0.0, actual_demand - on_hand)
        end_on_hand = on_hand - sold_qty
        stockout_flag = 1 if lost_sales > 0 else 0

        holding_cost = h * end_on_hand
        stockout_cost = b * lost_sales
        total_cost = holding_cost + stockout_cost + order_cost

        rows.append({
            "policy": policy,
            "item_id": item_id,
            "dept_id": dept_id,
            "t": t,
            "d": arr["d"][t],
            "date": str(arr["date"][t]),
            "p10": float(arr["p10"][t]),
            "p50": float(arr["p50"][t]),
            "p90": float(arr["p90"][t]),
            "forecast_y_pred": float(arr["y_pred"][t]),
            "starting_stock": starting_stock,
            "hist_mean_daily_sales": hist_mean,
            "sell_price_ref": sell_price_ref,
            "safety_stock": float(decision["safety_stock"]),
            "rop": float(decision["rop"]),
            "order_up_to": float(decision["order_up_to"]),
            "inventory_position": float(decision["inventory_position"]),
            "start_on_hand": float(start_on_hand),
            "arrival_qty": arrival_qty,
            "on_order_start": float(on_order_start),
            "order_qty": order_qty,
            "actual_demand": actual_demand,
            "sold_qty": float(sold_qty),
            "lost_sales": float(lost_sales),
            "end_on_hand": float(end_on_hand),
            "stockout_flag": stockout_flag,
            "holding_cost": float(holding_cost),
            "stockout_cost": float(stockout_cost),
            "order_cost": float(order_cost),
            "total_cost": float(total_cost),
        })
        on_hand = end_on_hand

    return rows


def aggregate_metrics(daily: pd.DataFrame, group_cols: list[str], config: dict = CONFIG) -> pd.DataFrame:
    """Aggregate daily replay rows into item-level or portfolio-level metrics."""
    lead = int(config["L"])
    records = []
    for key, g in daily.groupby(group_cols, sort=True):
        key_tuple = key if isinstance(key, tuple) else (key,)
        rec = dict(zip(group_cols, key_tuple))
        total_demand = float(g["actual_demand"].sum())
        total_sold = float(g["sold_qty"].sum())
        total_lost = float(g["lost_sales"].sum())
        n = len(g)
        rec.update({
            "n_item_days": int(n),
            "stockout_rate": float(g["stockout_flag"].sum()) / n,
            "fill_rate": (total_sold / total_demand) if total_demand > 0 else 1.0,
            "ending_on_hand": float(g.loc[g["t"] == HORIZON - 1, "end_on_hand"].sum()),
            "ending_on_order": float(g.loc[g["t"] + lead > HORIZON - 1, "order_qty"].sum()),
            "avg_daily_on_hand": float(g["end_on_hand"].mean()),
            "total_demand": total_demand,
            "total_sold": total_sold,
            "total_lost_sales": total_lost,
            "total_orders_placed": int((g["order_qty"] > 0).sum()),
            "total_order_qty": int(g["order_qty"].sum()),
            "holding_cost": float(g["holding_cost"].sum()),
            "stockout_cost": float(g["stockout_cost"].sum()),
            "order_cost": float(g["order_cost"].sum()),
            "total_cost": float(g["total_cost"].sum()),
        })
        records.append(rec)
    return pd.DataFrame.from_records(records)


def build_assumptions(hist: pd.DataFrame, split_summary: dict,
                      forecasts: dict[str, pd.DataFrame]) -> dict:
    """Construct the explicit synthetic-assumptions provenance document."""
    return {
        "disclaimer": DISCLAIMER,
        "synthetic_assumptions": True,
        "lead_time_L": L,
        "review_period_R": R,
        "starting_on_hand_rule": (
            "ceil(L * trailing 28-day mean val sales over d_1886..d_1913); "
            "strictly pre-test with zero access to test sales"
        ),
        "starting_on_order": STARTING_ON_ORDER,
        "unmet_demand_handling": "lost_sales",
        "holding_cost_h_per_unit_day": H,
        "stockout_penalty_b_per_unit_lost": B,
        "fixed_order_cost_K_per_order": K,
        "horizon_days": HORIZON,
        "test_days": {"start": TEST_START_DAY, "end": TEST_END_DAY},
        "val_days": {"start": VAL_START_DAY, "end": VAL_END_DAY},
        "formulas": {
            "horizon_safe_wrap": "utilde = u if u <= 27 else 21 + (u % 7)",
            "safety_stock": (
                "SS_i,L(t) = sqrt(sum_{u=t}^{t+L-1} max(0, p90_i(utilde) - p50_i(utilde))^2); "
                "p90 - p50 already embeds z_0.90 (~1.2816), so no extra z factor or second sigma buffer"
            ),
            "z_equivalence": (
                "under sigma_hat_u = (p90_i(utilde) - p50_i(utilde)) / z_0.90, "
                "SS_i,L(t) == z_0.90 * sqrt(sum_{u=t}^{t+L-1} sigma_hat_u^2)"
            ),
            "rop": "ROP_i(t) = sum_{u=t}^{t+L-1} p50_i(utilde) + SS_i,L(t)",
            "order_up_to": "S_i(t) = sum_{u=t}^{t+L+R-1} p50_i(utilde) + SS_i,L(t)",
            "order_qty": (
                "IP_i(t) = on_hand + on_order; "
                "Q_i,t = max(0, ceil(S_i(t) - IP_i(t))) if IP_i(t) <= ROP_i(t) else 0"
            ),
            "naive_baseline": (
                "SS = 0; ROP = L * hist_mean; S = (L + R) * hist_mean; "
                "no Phase 2 forecasts or intervals used"
            ),
        },
        "leak_free_rule": (
            "policy_decision(on_hand, on_order, forecast_slice, t, config) never receives y_true; "
            "y_true[t] is read only after the decision during demand realization"
        ),
        "starting_stock_metadata": {
            "n_items": int(len(hist)),
            "min_starting_stock": int(hist["starting_stock"].min()),
            "mean_starting_stock": float(hist["starting_stock"].mean()),
            "max_starting_stock": int(hist["starting_stock"].max()),
            "min_hist_mean_daily_sales": float(hist["hist_mean_daily_sales"].min()),
            "mean_hist_mean_daily_sales": float(hist["hist_mean_daily_sales"].mean()),
            "max_hist_mean_daily_sales": float(hist["hist_mean_daily_sales"].max()),
            "source_file": "data/processed/m5_ca1_foods_top50_clean.csv",
            "source_split": "val",
            "source_days": [VAL_START_DAY, VAL_END_DAY],
            "reference_sell_price_day": VAL_END_DAY,
        },
        "phase2_inputs": {
            "lightgbm_tweedie_n250": {
                "path": POLICY_INPUTS["lightgbm_tweedie_n250"]["file"],
                "rows": int(len(forecasts["lightgbm_tweedie_n250"])),
                "model_name": "tweedie_n250",
            },
            "classical_best_per_item": {
                "path": POLICY_INPUTS["classical_best_per_item"]["file"],
                "rows": int(len(forecasts["classical_best_per_item"])),
                "model_name": "classical_best_per_item",
            },
            "naive_trailing_mean": {
                "path": None,
                "rows": 0,
                "model_name": "naive_trailing_mean",
            },
            "split_summary": split_summary,
        },
    }


def simulate_all(hist: pd.DataFrame, meta: pd.DataFrame, forecasts: dict[str, pd.DataFrame],
                 config: dict = CONFIG) -> pd.DataFrame:
    """Run the 28-day replay across all 50 items x 3 policies."""
    daily_rows: list[dict] = []
    for policy in POLICIES:
        for item_id in sorted(meta.index.tolist()):
            daily_rows.extend(simulate_item_policy(policy, item_id, meta, forecasts, config))
    return pd.DataFrame(daily_rows, columns=DAILY_COLUMNS)


def run_simulation():
    """Run all 3 policy simulations and build all Phase 3 tables and assumptions."""
    hist, meta, lgbm, classical, split_summary = load_inputs()
    forecasts = {
        "lightgbm_tweedie_n250": lgbm,
        "classical_best_per_item": classical,
        "naive_trailing_mean": lgbm,
    }
    daily = simulate_all(hist, meta, forecasts, CONFIG)
    item_summary = aggregate_metrics(daily, ["policy", "item_id", "dept_id"])
    item_summary.insert(2, "starting_stock", item_summary["item_id"].map(meta["starting_stock"]).astype(int))
    item_summary.insert(3, "hist_mean_daily_sales", item_summary["item_id"].map(meta["hist_mean_daily_sales"]).astype(float))
    item_summary.insert(4, "sell_price_ref", item_summary["item_id"].map(meta["sell_price_ref"]).astype(float))
    item_summary = item_summary[ITEM_SUMMARY_COLUMNS]

    policy_summary = aggregate_metrics(daily, ["policy"])
    policy_summary.insert(1, "n_items", 50)
    policy_summary["policy"] = pd.Categorical(policy_summary["policy"], categories=POLICIES, ordered=True)
    policy_summary = policy_summary.sort_values("policy").reset_index(drop=True)
    policy_summary["policy"] = policy_summary["policy"].astype(str)
    policy_summary = policy_summary[POLICY_SUMMARY_COLUMNS]

    assumptions = build_assumptions(hist, split_summary, forecasts)
    return {
        "daily": daily,
        "item_summary": item_summary,
        "policy_summary": policy_summary,
        "assumptions": assumptions,
        "hist": hist,
        "forecasts": {"lightgbm_tweedie_n250": lgbm, "classical_best_per_item": classical},
    }


def export_tables(result: dict, out_dir: Path = TABLES_DIR) -> dict:
    """Write explicit assumptions JSON and the three Phase 3 CSV tables."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "phase3_assumptions.json").write_text(
        json.dumps(result["assumptions"], indent=2) + "\n", encoding="utf-8"
    )
    result["policy_summary"].to_csv(out_dir / "phase3_policy_summary.csv", index=False)
    result["item_summary"].to_csv(out_dir / "phase3_item_summary.csv", index=False)
    result["daily"].to_csv(out_dir / "phase3_daily_simulation.csv", index=False)
    return {
        "assumptions": str(out_dir / "phase3_assumptions.json"),
        "policy_summary": str(out_dir / "phase3_policy_summary.csv"),
        "item_summary": str(out_dir / "phase3_item_summary.csv"),
        "daily": str(out_dir / "phase3_daily_simulation.csv"),
    }


if __name__ == "__main__":
    res = run_simulation()
    print(res["policy_summary"].to_string(index=False))
