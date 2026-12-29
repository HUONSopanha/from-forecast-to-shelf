"""Train-only EDA artifact generation for the Phase 1 M5 slice."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf, pacf, adfuller

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "data/processed/m5_ca1_foods_top50_clean.csv"
TABLES = PROJECT / "reports/tables"; FIGS = PROJECT / "reports/figures"
def _adf(x):
    """Run a guarded Augmented Dickey-Fuller test on one series."""
    x = pd.Series(x).dropna()
    if len(x) < 30 or x.nunique() < 2: return np.nan, np.nan, False
    try: stat,p = adfuller(x, autolag="AIC", result_object=False)[:2]; return stat,p,p<.05
    except Exception: return np.nan,np.nan,False
def run_eda():
    """Compute Train-only diagnostics and save the Phase 1 tables and figures."""
    TABLES.mkdir(parents=True, exist_ok=True); FIGS.mkdir(parents=True, exist_ok=True)
    df=pd.read_csv(DATA, parse_dates=["date"])
    tr=df[df.split.eq("train")].copy(); agg=tr.groupby("date",as_index=True).sales.sum().sort_index()
    summ=tr.groupby("item_id").sales.agg(["sum","mean","median","std","min","max","count"]).reset_index(); summ.to_csv(TABLES/"item_summary_top50.csv",index=False)
    stls=[]
    for name,s in [("aggregate",agg)]+[(i,g.set_index("date").sales) for i,g in tr.groupby("item_id")]:
        s=s.sort_index().asfreq("D",fill_value=0); r=STL(s,period=7, robust=True).fit()
        trend_var=np.var(r.trend+r.resid); seasonal_var=np.var(r.seasonal+r.resid)
        trend_strength=max(0,1-np.var(r.resid)/trend_var) if trend_var else 0.0
        seasonal_strength=max(0,1-np.var(r.resid)/seasonal_var) if seasonal_var else 0.0
        stls.append({"series":name,"trend_strength":trend_strength,"seasonal_strength":seasonal_strength,"remainder_std":float(r.resid.std())})
    pd.DataFrame(stls).to_csv(TABLES/"stl_summary.csv",index=False)
    ac=acf(agg,nlags=35,fft=True); pa=pacf(agg,nlags=35,method="ywm"); pd.DataFrame({"lag":[1,7,14,21,28,35],"acf":[ac[i] for i in [1,7,14,21,28,35]],"pacf":[pa[i] for i in [1,7,14,21,28,35]]}).to_csv(TABLES/"acf_pacf_summary.csv",index=False)
    rows=[]
    for name,s in [("aggregate",agg)]+[(i,g.sales) for i,g in tr.groupby("item_id")]:
        for kind,x in [("raw",s),("first_diff",s.diff())]:
            stat,p,station=_adf(x); rows.append({"series":name,"transform":kind,"adf_statistic":stat,"p_value":p,"stationary_alpha_0_05":station})
    adf=pd.DataFrame(rows); adf.to_csv(TABLES/"adf_stationarity_results.csv",index=False)
    effects=[]
    for col,label in [("has_event","event"),("snap_CA","snap_CA")]:
        g=tr.groupby(col).sales.agg(["mean","median","count"]); effects.append({"effect":label,"group_0_mean":g.loc[0,"mean"],"group_1_mean":g.loc[1,"mean"],"lift_pct":(g.loc[1,"mean"]/g.loc[0,"mean"]-1)*100 if g.loc[0,"mean"] else np.nan,"price_sales_correlation":np.nan,"elasticity":np.nan})
    p=tr.dropna(subset=["sell_price"]); corr=p.sell_price.corr(p.sales); effects.append({"effect":"price","group_0_mean":np.nan,"group_1_mean":np.nan,"lift_pct":np.nan,"price_sales_correlation":corr,"elasticity":np.polyfit(np.log(p.sell_price.clip(lower=1e-9)),np.log(p.sales+1),1)[0],"price_available_rate":float(tr.price_available.mean())})
    pd.DataFrame(effects).to_csv(TABLES/"event_snap_price_effects.csv",index=False)
    fig,ax=plt.subplots(figsize=(12,4)); ax.plot(agg.index,agg); ax.axvspan(pd.Timestamp("2011-01-29"),pd.Timestamp("2016-03-27"),alpha=.1); ax.axvline(pd.Timestamp("2016-03-28"),color="orange"); ax.axvline(pd.Timestamp("2016-04-25"),color="red"); ax.set_title("Aggregate FOODS CA_1 Top-50 Sales"); fig.tight_layout(); fig.savefig(FIGS/"01_aggregate_sales_with_splits.png"); plt.close(fig)
    r=STL(agg.asfreq("D",fill_value=0),period=7,robust=True).fit(); fig=r.plot(); fig.set_size_inches(12,8); fig.tight_layout(); fig.savefig(FIGS/"02_stl_decomposition_train.png"); plt.close(fig)
    fig,axs=plt.subplots(2,1,figsize=(10,6)); axs[0].stem(range(36),ac); axs[0].set_title("Train Aggregate Sales ACF"); axs[0].set_xlabel("Lag (days)"); axs[0].set_ylabel("ACF"); axs[1].stem(range(36),pa); axs[1].set_title("Train Aggregate Sales PACF"); axs[1].set_xlabel("Lag (days)"); axs[1].set_ylabel("PACF"); fig.tight_layout(); fig.savefig(FIGS/"03_acf_pacf_train.png"); plt.close(fig)
    sns.histplot(data=adf[(adf["series"]!="aggregate")&(adf["transform"]=="raw")],x="p_value",bins=20); plt.title("ADF p-values for Top-50 Items (Train, Raw Series)"); plt.xlabel("ADF p-value"); plt.ylabel("Item count"); plt.tight_layout(); plt.savefig(FIGS/"04_adf_stationarity_top50.png"); plt.close()
    sns.barplot(data=pd.DataFrame(effects[:2]),x="effect",y="lift_pct"); plt.title("Event and SNAP Sales Lift (Train)"); plt.xlabel("Effect group"); plt.ylabel("Lift (%)"); plt.tight_layout(); plt.savefig(FIGS/"05_event_and_snap_effects_train.png"); plt.close()
    sns.scatterplot(data=p.sample(min(10000,len(p)),random_state=1),x="sell_price",y="sales",alpha=.2); plt.title("Price vs Sales (Train, Available Prices)"); plt.xlabel("Sell price"); plt.ylabel("Units sold"); plt.tight_layout(); plt.savefig(FIGS/"06_price_effects_train.png"); plt.close()
    metrics={"aggregate_train_sales":float(agg.sum()),"aggregate_train_mean_daily":float(agg.mean()),"adf_raw_stationary_items":int(adf.query("series != 'aggregate' and transform == 'raw'").stationary_alpha_0_05.sum()),"price_sales_correlation":float(corr),"price_available_rate_train":float(tr.price_available.mean())}; (TABLES/"eda_summary_metrics.json").write_text(json.dumps(metrics,indent=2))
    return metrics
