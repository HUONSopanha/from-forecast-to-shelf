"""Selected-order v2 SARIMAX forecast evaluation, P90 coverage, and inventory replay."""
from pathlib import Path
import sys
import numpy as np, pandas as pd
from scipy.stats import norm

ROOT=Path(__file__).resolve().parents[1]; T=ROOT/'reports/tables'; DATA=ROOT/'data/processed/m5_ca1_foods_top50_clean.csv'
sys.path.insert(0,str(ROOT)); import src.phase3_inventory as inv
from scripts.run_v2_sarimax_selection import css_fit, forecast, EXOG

Z90=float(norm.ppf(.90)); H=28

def fit_selected(df, sel):
    rows=[]; forecasts=[]
    for _,s in sel.sort_values('item_id').iterrows():
        item=s.item_id; g=df[df.item_id==item].sort_values('date'); tr,va,te=[g[g.split==z].sales.to_numpy(float) for z in ('train','val','test')]; xs=[g[g.split==z][EXOG].fillna(0).to_numpy(float) for z in ('train','val','test')]
        mu,sd=xs[0].mean(0),xs[0].std(0); sd[sd==0]=1.; xs=[(x-mu)/sd for x in xs]
        p,q,P,Q,d,D=[int(s[x]) for x in ('selected_p','selected_q','selected_P','selected_Q','d','D')]
        r=css_fit(tr,xs[0],p,q,P,Q,d,D)
        if r is None: raise RuntimeError(f'fit failed: {item}')
        pr=forecast(np.r_[tr,va],np.vstack(xs),r[0],p,q,P,Q,d,D,H); den=np.mean(np.diff(tr)**2); rms=float(np.sqrt(np.mean((te-pr)**2)/den))
        e=r[1]; sigma=float(np.std(e,ddof=1)); lo=np.maximum(0,pr-Z90*sigma); hi=np.maximum(0,pr+Z90*sigma)
        test=g[g.split=='test'][['d','date','sales']].copy(); test['item_id']=item; test['y_hat']=pr; test['q_lo']=lo; test['q_90']=hi; test['p50']=pr; test['p90']=hi; test['p10']=lo; test['forecast_y_pred']=pr; forecasts.append(test)
        rows.append({'item_id':item,'test_RMSSE_reproduced':rms,'frozen_test_RMSSE':float(pd.read_csv(T/'v2_forecast_metrics.csv').query('item_id==@item').test_RMSSE.iloc[0]),'rmsse_abs_diff':abs(rms-float(pd.read_csv(T/'v2_forecast_metrics.csv').query('item_id==@item').test_RMSSE.iloc[0]))})
    f=pd.concat(forecasts,ignore_index=True); return pd.DataFrame(rows),f

def main():
    df=pd.read_csv(DATA); sel=pd.read_csv(T/'v2_selected_orders.csv'); check,fc=fit_selected(df,sel)
    mean=float(check.test_RMSSE_reproduced.mean()); frozen=float(pd.read_csv(T/'v2_forecast_metrics.csv').test_RMSSE.mean())
    if abs(mean-frozen)>0.01: raise RuntimeError(f'RMSSE mismatch: {mean:.5f} vs {frozen:.5f}')
    fc['covered']=(fc.sales>=fc.q_lo)&(fc.sales<=fc.q_90); fc['interval_width']=fc.q_90-fc.q_lo; fc['pinball_q90']=np.where(fc.sales>=fc.q_90,.1*(fc.sales-fc.q_90),.9*(fc.q_90-fc.sales))
    agg={'item_id':'__aggregate__','n_days':len(fc),'coverage':float(fc.covered.mean()),'nominal_coverage':.90,'mean_interval_width':float(fc.interval_width.mean()),'mean_pinball_q90':float(fc.pinball_q90.mean()),'rmsse_reproduced_mean':mean,'rmsse_frozen_mean':frozen,'rmsse_v2_headline':.66766,'rmsse_v1_classical':.674,'rmsse_v1_lightgbm':.614}
    cov=fc.groupby('item_id').agg(n_days=('covered','size'),coverage=('covered','mean'),mean_interval_width=('interval_width','mean'),mean_pinball_q90=('pinball_q90','mean')).reset_index(); cov['nominal_coverage']=.90; cov['rmsse_reproduced']=cov.item_id.map(check.set_index('item_id').test_RMSSE_reproduced); cov=pd.concat([cov,pd.DataFrame([agg])],ignore_index=True); cov.to_csv(T/'v2_coverage_metrics.csv',index=False)
    base=inv.load_inputs(); hist,meta,lgbm,classic,split=base; v=fc.rename(columns={'y_hat':'y_pred'})[['item_id','d','date','p10','p50','p90','y_pred']].copy(); v['y_true']=fc.sales.to_numpy(); v['policy']='v2_sarimax'
    daily=[]
    for item in sorted(meta.index):
        sub=v[v.item_id==item].sort_values('d'); arr={'p10':sub.p10.to_numpy(),'p50':sub.p50.to_numpy(),'p90':sub.p90.to_numpy(),'y_pred':sub.y_pred.to_numpy(),'y_true':sub.y_true.to_numpy(),'d':sub.d.tolist(),'date':sub.date.tolist(),'use_uncertainty':True}; inv.POLICY_INPUTS['v2_sarimax']={'use_uncertainty':True}; inv.POLICIES=('v2_sarimax',); inv._build_forecast_arrays=lambda policy,item_id,meta,forecasts, _arr=arr: _arr; daily.extend(inv.simulate_item_policy('v2_sarimax',item,meta,{'v2_sarimax':v}))
    d=pd.DataFrame(daily); item=inv.aggregate_metrics(d,['policy','item_id','dept_id']); pol=inv.aggregate_metrics(d,['policy']); pol.insert(1,'n_items',50); pol['benchmark']='v2_sarimax'; pol.to_csv(T/'v2_inventory_policy_summary.csv',index=False); item.to_csv(T/'v2_inventory_item_summary.csv',index=False); d.to_csv(T/'v2_inventory_daily_simulation.csv',index=False)
    pd.DataFrame({'figure':[],'source':[]}).to_csv(T/'v2_figures_manifest.csv',index=False)
    return mean

if __name__=='__main__':
    print(f'v2 RMSSE: {main():.5f}')
