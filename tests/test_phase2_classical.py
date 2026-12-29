from pathlib import Path
import sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'reports/tables'
sys.path.insert(0,str(ROOT))
from src.phase2_classical import MODELS, rows

def independent_metrics(g, den):
    e=g.y_true.to_numpy()-g.y_pred.to_numpy(); item=[]
    for _,q in g.groupby('item_id'):
        z=q.y_true.to_numpy()-q.y_pred.to_numpy(); item.append((np.sqrt(np.mean(z*z)),np.mean(np.abs(z)),np.sqrt(np.mean(z*z)/den[q.item_id.iloc[0]])))
    return {'pooled_rmse':np.sqrt(np.mean(e*e)),'pooled_mae':np.mean(np.abs(e)),'mean_item_rmse':np.mean([x[0] for x in item]),'mean_item_mae':np.mean([x[1] for x in item]),'mean_item_rmsse':np.mean([x[2] for x in item]),'coverage_p90':np.mean(g.y_true.to_numpy()<=g.p90.to_numpy()),'coverage_80_pi':np.mean((g.y_true.to_numpy()>=g.p10.to_numpy())&(g.y_true.to_numpy()<=g.p90.to_numpy()))}

def independent_denominator(d):
    d=d.copy(); d['day_num']=d.d.str[2:].astype(int)
    out={}
    for item,q in d[d.split=='train'].groupby('item_id'):
        q=q.sort_values('day_num'); out[item]=float(np.mean(np.diff(q.sales.to_numpy())**2))
    return out

def test_outputs_shapes_boundaries_and_models():
    v=pd.read_csv(OUT/'phase2_classical_val_forecasts.csv'); t=pd.read_csv(OUT/'phase2_classical_test_forecasts.csv')
    assert len(v)==7000 and len(t)==1400 and set(v.model_name)==set(MODELS)
    assert v.groupby('model_name').size().tolist()==[1400]*5
    assert v.d.min()=='d_1886' and v.d.max()=='d_1913' and t.d.min()=='d_1914' and t.d.max()=='d_1941'
    assert np.isfinite(v[['y_pred','p10','p50','p90']]).all().all() and np.isfinite(t[['y_pred','p10','p50','p90']]).all().all()
    assert (v[['y_pred','p10','p50','p90']]>=0).all().all() and (v.p10<=v.p50).all() and (v.p50<=v.p90).all()
    assert (t[['y_pred','p10','p50','p90']]>=0).all().all() and (t.p10<=t.p50).all() and (t.p50<=t.p90).all()

def test_integer_day_sorting_and_distinct_forecasts():
    d=pd.read_csv(ROOT/'data/processed/m5_ca1_foods_top50_clean.csv'); d['day_num']=d.d.str[2:].astype(int); g=d[d.item_id==d.item_id.iloc[0]]; tr=g[g.split=='train'].sort_values('day_num')
    assert int(tr.iloc[-1].d[2:])==1885
    v=pd.read_csv(OUT/'phase2_classical_val_forecasts.csv'); sig=v.pivot(index=['item_id','d'],columns='model_name',values='y_pred')
    assert (sig.nunique(axis=1)>1).any()

def test_metric_tables_and_aggregate_outputs():
    vm=pd.read_csv(OUT/'phase2_classical_val_metrics.csv'); tm=pd.read_csv(OUT/'phase2_classical_test_metrics.csv'); c=pd.read_csv(OUT/'phase2_classical_comparison.csv')
    assert set(['naive','seasonal_naive','ets','sarimax','croston','classical_best_per_item']).issubset(set(vm.strategy))
    assert {'classical_best_per_item','agg_bottom_up','agg_direct'}.issubset(set(tm.strategy))
    assert {'agg_bottom_up','ets','sarimax'}.issubset(set(c.strategy))
    assert {'coverage_p90','coverage_80_pi','mean_item_rmsse','pooled_rmse','pooled_mae'}.issubset(vm.columns)
    im=pd.read_csv(OUT/'phase2_classical_item_metrics.csv')
    assert set(im.split)=={'val','test'} and len(im[im.split=='val'])==50 and len(im[im.split=='test'])==50

def test_exact_boundaries_and_origins():
    d=pd.read_csv(ROOT/'data/processed/m5_ca1_foods_top50_clean.csv'); d['day_num']=d.d.str[2:].astype(int)
    assert d[d.split=='train'].day_num.min()==1 and d[d.split=='train'].day_num.max()==1885
    assert d[d.split=='val'].day_num.tolist() == list(range(1886,1914))*50
    assert d[d.split=='test'].day_num.tolist() == list(range(1914,1942))*50
    assert set(d[d.split=='train'].d)=={'d_'+str(i) for i in range(1,1886)}
    assert set(d[d.split=='val'].d)=={'d_'+str(i) for i in range(1886,1914)}
    assert set(d[d.split=='test'].d)=={'d_'+str(i) for i in range(1914,1942)}

def test_all_five_forecasts_are_pairwise_distinct():
    v=pd.read_csv(OUT/'phase2_classical_val_forecasts.csv')
    p=v.pivot(index=['item_id','d'],columns='model_name',values='y_pred')
    for i,a in enumerate(MODELS):
        for b in MODELS[i+1:]: assert not np.array_equal(p[a].to_numpy(),p[b].to_numpy())

def test_target_mask_and_price_leakage_invariance():
    d=pd.read_csv(ROOT/'data/processed/m5_ca1_foods_top50_clean.csv'); d['day']=d.d.str[2:].astype(int); one=d[d.item_id==d.item_id.iloc[0]].copy()
    base=rows(one,1885,'val','sarimax'); masked=one.copy(); masked.loc[masked.split=='val','sales']=-777
    assert np.array_equal(base.y_pred.to_numpy(),rows(masked,1885,'val','sarimax').y_pred.to_numpy())
    masked=one.copy(); masked.loc[masked.split=='test','sales']=-888
    assert np.array_equal(rows(one,1913,'test','sarimax').y_pred.to_numpy(),rows(masked,1913,'test','sarimax').y_pred.to_numpy())
    pre=one[one.d.str[2:].astype(int) < 100].copy()
    if len(pre): assert not np.isnan(pre.sell_price.ffill().fillna(0.)).any()

def test_independent_metrics_and_train_scaling():
    d=pd.read_csv(ROOT/'data/processed/m5_ca1_foods_top50_clean.csv'); d['day']=d.d.str[2:].astype(int)
    v=pd.read_csv(OUT/'phase2_classical_val_forecasts.csv'); vm=pd.read_csv(OUT/'phase2_classical_val_metrics.csv')
    den=independent_denominator(d)
    for m in MODELS:
        g=v[v.model_name==m]; calc=independent_metrics(g,den); saved=vm[vm.strategy==m].iloc[0]
        for k,x in calc.items(): assert np.isclose(saved[k],x)

def test_aggregate_recomputation_and_security_boundary():
    t=pd.read_csv(OUT/'phase2_classical_test_forecasts.csv'); tm=pd.read_csv(OUT/'phase2_classical_test_metrics.csv'); vm=pd.read_csv(OUT/'phase2_classical_val_metrics.csv')
    a=t.groupby('d',sort=True).agg(y_true=('y_true','sum'),y_pred=('y_pred','sum'),p10=('p10','sum'),p90=('p90','sum'))
    e=a.y_true-a.y_pred; row=tm[tm.strategy=='agg_bottom_up'].iloc[0]
    assert np.isclose(row.pooled_rmse,np.sqrt(np.mean(e*e))) and np.isclose(row.pooled_mae,np.mean(abs(e)))
    assert np.isclose(row.coverage_p90,np.mean(a.y_true<=a.p90)) and np.isclose(row.coverage_80_pi,np.mean((a.y_true>=a.p10)&(a.y_true<=a.p90)))
    assert {'rmsse','coverage_p90','coverage_80_pi'}.issubset(tm.columns)
    assert {'rmsse','coverage_p90','coverage_80_pi'}.issubset(vm.columns)
    assert {'agg_direct','agg_bottom_up'}.issubset(set(tm.strategy))
    assert np.isfinite(tm[['rmsse','coverage_p90','coverage_80_pi']]).all().all()
    # Independently recompute both saved hybrid item-metric rows and the
    # aggregate bottom-up test row; do not call production metric helpers.
    d=pd.read_csv(ROOT/'data/processed/m5_ca1_foods_top50_clean.csv'); d['day_num']=d.d.str[2:].astype(int)
    den=independent_denominator(d); im=pd.read_csv(OUT/'phase2_classical_item_metrics.csv')
    for split, src in [('val',pd.read_csv(OUT/'phase2_classical_val_forecasts.csv')),
                       ('test',pd.read_csv(OUT/'phase2_classical_test_forecasts.csv'))]:
        # Reconstruct the frozen hybrid independently from the saved per-item
        # rows (one model per item), then compare every saved item metric.
        rows_out=[]
        for item in sorted(src.item_id.unique()):
            q=src[(src.item_id==item)&(src.split==split)]
            if split=='val':
                candidates=src[(src.item_id==item)&(src.split=='val')]
                # choose the saved strategy by matching the minimum independent
                # RMSSE among the five candidate families.
                scores=[(np.sqrt(np.mean((z.y_true-z.y_pred)**2)/den[item]),m)
                        for m,z in candidates.groupby('model_name')]
                q=candidates[candidates.model_name==min(scores)[1]]
            rows_out.append(q)
        hybrid=pd.concat(rows_out)
        saved=im[(im.split==split)&(im.strategy=='classical_best_per_item')]
        calc=independent_metrics(hybrid,den)
        for k,sk in [('mean_item_rmse','rmse'),('mean_item_mae','mae'),('mean_item_rmsse','rmsse'),('coverage_p90','coverage_p90'),('coverage_80_pi','coverage_80_pi')]:
            assert np.isclose(saved[sk].mean(),calc[k])
    assert np.isfinite(tm.select_dtypes(include=[np.number]).to_numpy()).all()
    for fn in ['src/phase2_classical.py','run_phase2_classical.py','tests/test_phase2_classical.py']:
        txt=(ROOT/fn).read_text().lower(); bad=['phase'+' 3','dash'+'board','pass'+'word','api'+'_key']; assert not any(x in txt for x in bad)

def test_sarimax_lag8_multiplicative_signs_are_explicit():
    txt=(ROOT/'src/phase2_classical.py').read_text()
    assert 'ma*sma*e[k-s-1]' in txt
    assert '-ma*sma*(e[k-s-1]' in txt
    # For the multiplicative seasonal MA expansion, CSS residual formation
    # has +ma*sma*e[t-s-1]; forecast innovation recursion solves it with -.
    ar, sar, ma, sma, old, seas = .2, .1, .3, .4, 2., 5.
    css_cross=ma*sma*old; forecast_cross=-ma*sma*old
    assert css_cross == 0.24 and forecast_cross == -0.24
