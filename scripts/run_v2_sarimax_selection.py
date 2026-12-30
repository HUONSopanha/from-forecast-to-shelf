"""v2 CSS-SARIMAX order selection across the 36-model grid."""
from pathlib import Path
from datetime import datetime, timezone
import sys, warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from statsmodels.tsa.stattools import acf, pacf, adfuller
from statsmodels.stats.diagnostic import acorr_ljungbox

ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/'data/processed/m5_ca1_foods_top50_clean.csv'; OUT=ROOT/'reports/tables'
P,Q,SP,SQ,M,H=[0,1,2],[0,1,2],[0,1],[0,1],7,28; EXOG=['snap_CA','has_event','sell_price','price_available']; MAX_LAG=7

def transform(x,d,D):
    z=np.asarray(x,float)
    if D: z=z[M:]-z[:-M]
    if d: z=np.diff(z)
    return z

def texog(x,d,D):
    z=np.asarray(x,float)
    if D: z=z[M:]
    if d: z=z[1:]
    return z

def _eacf(z):
    out={}
    for p in range(3):
        if p==0: r=z-np.mean(z)
        else:
            yy=z[p:]; X=np.column_stack([z[p-k-1:len(z)-k-1] for k in range(p)]); X=np.c_[np.ones(len(X)),X]
            r=yy-X@np.linalg.lstsq(X,yy,rcond=None)[0]
        av=acf(r,nlags=3,fft=True)
        for q in range(3): out[f'eacf_{p}_{q}']=float(av[q+1])
    return out

def identify(y):
    y=np.asarray(y,float)
    try: adfp=float(adfuller(y,autolag='AIC')[1])
    except Exception: adfp=np.nan
    d=int(not(np.isfinite(adfp) and adfp<=.05)); D=int(np.var(y[M:]-y[:-M])<.9*np.var(y)); z=transform(y,d,D)
    nl=min(14,max(1,len(z)//3))
    try: av=acf(z,nlags=nl,fft=True); pv=pacf(z,nlags=nl,method='ywm')
    except Exception: av=pv=np.full(nl+1,np.nan)
    ec=_eacf(z); ep,eq=map(int,min(ec,key=lambda k:abs(ec[k])).split('_')[1:])
    return d,D,{'adf_pvalue':adfp,'acf_lag1':float(av[1]),'acf_lag7':float(av[7]) if len(av)>7 else np.nan,'pacf_lag1':float(pv[1]),'pacf_lag7':float(pv[7]) if len(pv)>7 else np.nan,'acf_suggested_p':int(np.nanargmin(abs(av[1:3]))+1),'pacf_suggested_p':int(np.nanargmin(abs(pv[1:3]))+1),'eacf_suggested_p':ep,'eacf_suggested_q':eq,'identification_source':'train_only_ACF_PACF_EACF_ADF',**ec}

def css_fit(y,x,p,q,P,Q,d,D):
    z,ex=transform(y,d,D),texog(x,d,D)
    if len(z)!=len(ex) or len(z)<=MAX_LAG+8: return None
    kx=ex.shape[1]
    def residual(th):
        beta,rest=th[:kx],th[kx:]; c=rest[0]; ar=rest[1:1+p]; ma=rest[1+p:1+p+q]; sar=rest[1+p+q:1+p+q+P]; sma=rest[1+p+q+P:]
        e=np.zeros(len(z))
        for t in range(len(z)):
            pred=c+float(ex[t]@beta)+sum(ar[j]*z[t-j-1] for j in range(p) if t>j)+sum(sar[j]*z[t-M*(j+1)] for j in range(P) if t>M*(j+1)-1)+sum(ma[j]*e[t-j-1] for j in range(q) if t>j)+sum(sma[j]*e[t-M*(j+1)] for j in range(Q) if t>M*(j+1)-1)
            e[t]=z[t]-pred
        return e[MAX_LAG:]
    nr=1+p+q+P+Q; k=kx+nr; x0=np.zeros(k); x0[kx]=np.mean(z[MAX_LAG:])
    try:
        fit=minimize(lambda th:float(np.sum(np.square(np.clip(residual(th),-1e6,1e6)))),x0,method='L-BFGS-B',bounds=[(-1e6,1e6)]*kx+[(-1e6,1e6)]+[(-.98,.98)]*(nr-1),options={'maxiter':8,'maxfun':120})
        e=residual(fit.x); sse=float(e@e); nobs=len(e)
        if not np.isfinite(sse) or nobs<=k:return None
        ll=-nobs/2*(np.log(2*np.pi)+np.log(max(sse/nobs,1e-12))+1)
        return fit,e,nobs,-2*ll+2*k,-2*ll+k*np.log(nobs),k
    except Exception:return None

def forecast(y,x,fit,p,q,P,Q,d,D,h):
    th=fit.x; z=transform(y,d,D).tolist(); ex=texog(x,d,D).tolist(); kx=len(ex[0]); beta,rest=th[:kx],th[kx:]; c=rest[0]; ar=rest[1:1+p]; ma=rest[1+p:1+p+q]; sar=rest[1+p+q:1+p+q+P]; sma=rest[1+p+q+P:]; e=[0.]*len(z)
    def one(t): return c+float(np.asarray(ex[t])@beta)+sum(ar[j]*z[t-j-1] for j in range(p) if t>j)+sum(sar[j]*z[t-M*(j+1)] for j in range(P) if t>M*(j+1)-1)+sum(ma[j]*e[t-j-1] for j in range(q) if t>j)+sum(sma[j]*e[t-M*(j+1)] for j in range(Q) if t>M*(j+1)-1)
    for t in range(len(z)):e[t]=z[t]-one(t)
    for _ in range(h):z.append(one(len(z)));e.append(0.)
    zz=np.asarray(z[-h:]); base=np.asarray(y,float)
    if d: base=np.r_[base,np.zeros(h)];base[len(y):]=base[len(y)-1]+np.cumsum(zz)
    else:base=np.r_[base,zz]
    if D:
        hist=np.asarray(y,float).tolist()
        for v in zz:hist.append(v+hist[-M])
        return np.maximum(0,np.asarray(hist[-h:]))
    return np.maximum(0,base[-h:])

def save(name,rows):pd.DataFrame(rows).to_csv(OUT/name,index=False)

def main(limit=50):
    OUT.mkdir(parents=True,exist_ok=True); df=pd.read_csv(DATA); items=sorted(df.item_id.unique())[:limit]
    files={'cand':'v2_candidate_order_metrics.csv','sel':'v2_selected_orders.csv','diag':'v2_ljung_box_diagnostics.csv','fc':'v2_forecast_metrics.csv','id':'v2_identification_summary.csv','ck':'v2_item_checkpoints.csv'}; data={k:[] for k in files}
    for k,f in files.items():
        if (OUT/f).exists():
            try:data[k]=pd.read_csv(OUT/f).to_dict('records')
            except Exception:pass
    done={r['item_id'] for r in data['ck'] if r.get('status')=='complete'}
    for ix,item in enumerate(items,1):
        if item in done:print(f'resume: skip {item} ({ix}/{len(items)})',flush=True);continue
        g=df[df.item_id==item].sort_values('date'); tr,va,te=[g[g.split==s].sales.to_numpy(float) for s in ('train','val','test')]; xtr,xva,xte=[g[g.split==s][EXOG].fillna(0).to_numpy(float) for s in ('train','val','test')]
        mu,sd=xtr.mean(0),xtr.std(0);sd[sd==0]=1.;xtr,xva,xte=[(x-mu)/sd for x in (xtr,xva,xte)];d,D,ident=identify(tr);fits=[]
        for p in P:
            for q in Q:
                for sp in SP:
                    for sq in SQ:
                        r=css_fit(tr,xtr,p,q,sp,sq,d,D);row=dict(item_id=item,p=p,q=q,P=sp,Q=sq,d=d,D=D,transformation='raw',estimation='CSS_SARIMAX',exog=','.join(EXOG),converged=bool(r and r[0].success),optimizer_status=(r[0].message if r else 'failed'),sample_size=(r[2] if r else len(transform(tr,d,D))-MAX_LAG),AIC=(r[3] if r else np.nan),BIC=(r[4] if r else np.nan),estimation_start=MAX_LAG);data['cand']=[z for z in data['cand'] if not(z.get('item_id')==item and all(z.get(a)==row[a] for a in ('p','q','P','Q')))] + [row]
                        if r:fits.append((row,r))
        if not fits:data['ck'].append(dict(item_id=item,status='failed',updated_utc=datetime.now(timezone.utc).isoformat(),reason='no_converged_candidate'));save(files['ck'],data['ck']);continue
        fits.sort(key=lambda z:z[0]['BIC']);bicbest,br=fits[0];near=[z for z in fits if z[0]['BIC']-bicbest['BIC']<=2+1e-12];den=np.mean(np.diff(tr)**2);scores=[]
        for row,r in near:
            pr=forecast(tr,np.vstack([xtr,xva]),r[0],row['p'],row['q'],row['P'],row['Q'],d,D,len(va));scores.append((float(np.sqrt(np.mean((va-pr)**2)/den)) if den else np.nan,row,r))
        if len(near)>1:chosen_rmsse,chosen,cr=min([s for s in scores if np.isfinite(s[0])] or scores,key=lambda z:z[0]);rule='validation_RMSSE_tiebreak_delta_BIC_le_2'
        else:chosen_rmsse,chosen,cr=scores[0];rule='minimum_BIC_no_near_tie'
        data['sel']=[z for z in data['sel'] if z.get('item_id')!=item]+[dict(item_id=item,selected_p=chosen['p'],selected_q=chosen['q'],selected_P=chosen['P'],selected_Q=chosen['Q'],d=d,D=D,transformation='raw',estimation='CSS_SARIMAX',exog=','.join(EXOG),selected_AIC=chosen['AIC'],selected_BIC=chosen['BIC'],bic_delta_to_min=chosen['BIC']-bicbest['BIC'],near_tie_count=len(near),selection_rule=rule,validation_RMSSE_near_tie=chosen_rmsse,**ident)]
        e=cr[1];lag=min(14,max(1,len(e)//5))
        try:lb=acorr_ljungbox(e,lags=[lag],return_df=True).iloc[0];stat,pv=float(lb['lb_stat']),float(lb['lb_pvalue']);status='ok'
        except Exception:stat=pv=np.nan;status='insufficient_or_failed'
        data['diag']=[z for z in data['diag'] if z.get('item_id')!=item]+[dict(item_id=item,selected_p=chosen['p'],selected_q=chosen['q'],selected_P=chosen['P'],selected_Q=chosen['Q'],ljung_box_lag=lag,ljung_box_stat=stat,ljung_box_pvalue=pv,diagnostic_status=status)]
        pr=forecast(np.r_[tr,va],np.vstack([xtr,xva,xte]),cr[0],chosen['p'],chosen['q'],chosen['P'],chosen['Q'],d,D,len(te));data['fc']=[z for z in data['fc'] if z.get('item_id')!=item]+[dict(item_id=item,selected_p=chosen['p'],selected_q=chosen['q'],selected_P=chosen['P'],selected_Q=chosen['Q'],test_RMSSE=float(np.sqrt(np.mean((te-pr)**2)/den)) if den else np.nan)];data['id']=[z for z in data['id'] if z.get('item_id')!=item]+[dict(item_id=item,d=d,D=D,**ident)];data['ck']=[z for z in data['ck'] if z.get('item_id')!=item]+[dict(item_id=item,status='complete',updated_utc=datetime.now(timezone.utc).isoformat(),candidates=36,selected_order=f"({chosen['p']},{d},{chosen['q']})x({chosen['P']},{D},{chosen['Q']})7")]
        for k,f in files.items():save(f,data[k])
        done.add(item);print(f'completed {item} ({ix}/{len(items)}); {len(done)}/{len(items)} committed',flush=True)
    print(f'completed/resumed {len(done)} of {len(items)} items')

if __name__=='__main__':
    with warnings.catch_warnings():warnings.simplefilter('ignore');main(int(sys.argv[1]) if len(sys.argv)>1 else 50)
