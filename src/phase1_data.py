"""Build the read-only M5 source into the scoped Phase 1 dataset."""

from pathlib import Path
import json
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
SOURCE = Path(r"D:\I5\TSA\M5\m5-forecasting-accuracy")
TRAIN_DAYS = [f"d_{i}" for i in range(1, 1886)]
ALL_DAYS = [f"d_{i}" for i in range(1, 1942)]
SPLITS = {"train": (1, 1885), "val": (1886, 1913), "test": (1914, 1941)}

def _split(i):
    """Return the immutable split name for an integer day index."""
    if i <= 1885:
        return "train"
    if i <= 1913:
        return "val"
    return "test"

def build_data():
    """Create the scoped long-form CSV and split manifest."""
    out = PROJECT / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    sales = pd.read_csv(SOURCE / "sales_train_evaluation.csv")
    scope = sales[(sales.cat_id == "FOODS") & (sales.store_id == "CA_1")].copy()
    totals = scope[TRAIN_DAYS].sum(axis=1).sort_values(ascending=False, kind="mergesort")
    top = scope.loc[totals.index].head(50).copy()
    top50 = top[["item_id", "dept_id"]].copy()
    top50["train_sales_total"] = top[TRAIN_DAYS].sum(axis=1).to_numpy()
    top50["rank"] = range(1, 51)
    top50.to_csv(out / "top50_items.csv", index=False)

    cal = pd.read_csv(SOURCE / "calendar.csv", usecols=["date", "wm_yr_wk", "weekday", "wday", "month", "year", "event_name_1", "event_type_1", "event_name_2", "event_type_2", "snap_CA", "d"])
    cal = cal[cal.d.isin(ALL_DAYS)].copy()
    cal["d_num"] = cal.d.str.split("_").str[1].astype(int)
    cal = cal.sort_values("d_num").reset_index(drop=True)
    cal["split"] = cal.d_num.map(_split)
    for c in ["event_name_1", "event_type_1", "event_name_2", "event_type_2"]:
        cal[c] = cal[c].fillna("None")
    cal["has_event"] = ((cal.event_name_1 != "None") | (cal.event_name_2 != "None")).astype(int)
    long = top.melt(id_vars=["item_id","dept_id","store_id","cat_id"], value_vars=ALL_DAYS, var_name="d", value_name="sales")
    long = long.merge(cal.drop(columns=["date", "d_num"]), on="d", how="left")
    long["date"] = pd.to_datetime(long["d"].map(dict(zip(cal.d, cal.date))))
    prices = pd.read_csv(SOURCE / "sell_prices.csv")
    prices = prices[prices.store_id.eq("CA_1") & prices.item_id.isin(top50.item_id)]
    long = long.merge(prices, on=["store_id","item_id","wm_yr_wk"], how="left")
    long["price_available"] = long.sell_price.notna().astype(int)
    long = long.sort_values(["item_id","date"]).reset_index(drop=True)
    cols = ["item_id","dept_id","store_id","cat_id","d","date","wm_yr_wk","sales","split","weekday","wday","month","year","event_name_1","event_type_1","event_name_2","event_type_2","has_event","snap_CA","sell_price","price_available"]
    long = long[cols]
    long.to_csv(out / "m5_ca1_foods_top50_clean.csv", index=False)
    val = pd.read_csv(SOURCE / "sales_train_validation.csv")
    ev = sales.set_index("id").loc[scope.id, ALL_DAYS[:1913]]
    val_ids = scope.id.str.replace("_evaluation", "_validation", regex=False)
    vv = val.set_index("id").loc[val_ids, ALL_DAYS[:1913]]
    ev.index = ev.index.str.replace("_evaluation", "", regex=False)
    vv.index = vv.index.str.replace("_validation", "", regex=False)
    ev = ev.sort_index().astype(int)
    vv = vv.sort_index().astype(int)
    summary = {"splits": {}, "row_count": len(long), "item_count": 50, "validation_match": bool(ev.equals(vv)), "validation_rows_checked": len(ev), "source_root": str(SOURCE)}
    for name,(a,b) in SPLITS.items():
        sub = cal[cal.d_num.between(a, b)]
        summary["splits"][name] = {"start_day": f"d_{a}", "end_day": f"d_{b}", "start_date": str(pd.to_datetime(sub.date.iloc[0]).date()), "end_date": str(pd.to_datetime(sub.date.iloc[-1]).date()), "days": b-a+1, "rows": int((b-a+1)*50)}
    (out / "split_summary.json").write_text(json.dumps(summary, indent=2))
    return long

if __name__ == "__main__": build_data()
