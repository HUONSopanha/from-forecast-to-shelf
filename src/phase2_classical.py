"""Leak-free classical forecasting pipeline."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize

H=28; MODELS=("naive","seasonal_naive","ets","sarimax","croston")
ROOT=Path(__file__).resolve().parents[1]; INPUT=ROOT/'data/processed/m5_ca1_foods_top50_clean.csv'; OUT=ROOT/'reports/tables'

def _ets(y,h):
    y=np.asarray(y,float); n=len(y); s=7
    if n<14:return np.repeat(y[-1] if n else 0.,h)
    L=np.mean(y[:s]); T=(np.mean(y[s:2*s])-L)/s; S=np.resize(y[:s]-L,s)
    def fit(par, ret=False):
        a,b,g,phi=par; l=L; t=T; ss=S.copy(); pred=[]
        for i,x in enumerate(y):
            pred.append(l+phi*t+ss[i%s]); nl=a*(x-ss[i%s])+(1-a)*(l+phi*t); t=b*(nl-l)+(1-b)*phi*t; ss[i%s]=g*(x-nl)+(1-g)*ss[i%s]; l=nl
        if not ret:return np.mean((y-np.asarray(pred))**2)
        return np.array([l+(phi**(j+1))*t+ss[(n+j)%s] for j in range(h)])
    o=minimize(fit,[.2,.05,.1,.9],method='L-BFGS-B',bounds=[(.01,.99)]*3+[(.7,.999)],options={'maxiter':80})
    return fit(o.x,True)

def _sarimax_css(y,frame,h):
    y=np.asarray(y,float); ex=frame[['snap_CA','has_event','sell_price','price_available']].astype(float).copy(); ex.sell_price=ex.sell_price.ffill().fillna(0.)
    X=np.column_stack([np.ones(len(ex)),ex.to_numpy()]); n=len(y); s=7
    if n < 3*s+4:return np.repeat(y[-1] if n else 0.,h)
    Xh=X[:n]; dy=y[s:]-y[:-s]; dX=Xh[s:]-Xh[:-s]; beta=np.linalg.lstsq(dX,dy,rcond=None)[0]
    def residual(par):
        b=par[:X.shape[1]]; ar,sar,ma,sma=par[X.shape[1]:]; w=dy-dX@b; e=np.zeros(len(w))
        for k in range(len(w)):
            v=w[k]
            if k>=1:v-=ar*w[k-1]+ma*e[k-1]
            if k>=s:v-=sar*w[k-s]+sma*e[k-s]
            if k>=s+1:v+=ar*sar*w[k-s-1]+ma*sma*e[k-s-1]
            e[k]=v
        return e
    start=np.r_[beta,.2,.1,.05,.05]
    try:
        def objective(p):
            r=np.nan_to_num(residual(p)[s:],nan=1e6,posinf=1e6,neginf=-1e6)
            return float(np.mean(np.clip(r,-1e6,1e6)**2))
        fit=minimize(objective,start,method='L-BFGS-B',bounds=[(-1000,1000)]*X.shape[1]+[(-.98,.98)]*4,options={'maxiter':50})
        par=fit.x if fit.success and np.isfinite(fit.fun) else start
    except Exception: par=start
    b=par[:X.shape[1]]; ar,sar,ma,sma=par[X.shape[1]:]; w=list(dy-dX@b); e=list(residual(par)); z=list(y-b@X[:n].T)
    for j in range(h):
        # CSS residuals use the multiplicative seasonal MA expansion with a
        # positive cross term; solving the innovation equation for a forecast
        # moves that cross term to the other side.
        k=n-s+j; wk=ar*(w[k-1] if k>0 else 0.)+sar*(w[k-s] if k>=s else 0.)-ar*sar*(w[k-s-1] if k>=s+1 else 0.)+ma*(e[k-1] if k>0 else 0.)+sma*(e[k-s] if k>=s else 0.)-ma*sma*(e[k-s-1] if k>=s+1 else 0.)
        w.append(wk); e.append(0.); z.append(z[-s]+wk)
    return np.asarray(z[-h:])+X[n:n+h]@b

def _croston(y,h):
    nz=np.flatnonzero(np.asarray(y)>0)
    if not len(nz):return np.zeros(h)
    q=float(y[nz[0]]); p=float(nz[0]+1); last=nz[0]
    for i in nz[1:]:q=.1*y[i]+.9*q;p=.1*(i-last)+.9*p;last=i
    return np.repeat(max(0.,.95*q/p),h)

def forecast(model,y,frame,h=H):
    y=np.asarray(y,float)
    if model=='naive':p=np.repeat(y[-1],h)
    elif model=='seasonal_naive':p=np.resize(y[-7:],h)
    elif model=='ets':p=_ets(y,h)
    elif model=='sarimax':p=_sarimax_css(y,frame,h)
    else:p=_croston(y,h)
    return np.maximum(0.,p)

def _den(df):return {i:float(np.mean(np.diff(g.sort_values('day').sales)**2)) for i,g in df[df.split=='train'].groupby('item_id')}
def _metrics(f,den):
    rows=[]
    for i,g in f.groupby('item_id'):
        e=g.y_true.to_numpy()-g.y_pred.to_numpy();d=den.get(i,0.);rows.append({'item_id':i,'rmse':np.sqrt(np.mean(e*e)),'mae':np.mean(abs(e)),'rmsse':np.sqrt(np.mean(e*e)/d) if d>0 else 0.,'coverage_p90':np.mean(g.y_true<=g.p90),'coverage_80_pi':np.mean((g.y_true>=g.p10)&(g.y_true<=g.p90))})
    return pd.DataFrame(rows)
def summary(f,den):
    im=_metrics(f,den);e=f.y_true.to_numpy()-f.y_pred.to_numpy();return {'rmse':np.sqrt(np.mean(e*e)),'mae':np.mean(abs(e)),'rmsse':im.rmsse.mean(),'mean_item_rmse':im.rmse.mean(),'mean_item_mae':im.mae.mean(),'mean_item_rmsse':im.rmsse.mean(),'pooled_rmse':np.sqrt(np.mean(e*e)),'pooled_mae':np.mean(abs(e)),'coverage_p90':np.mean(f.y_true<=f.p90),'coverage_80_pi':np.mean((f.y_true>=f.p10)&(f.y_true<=f.p90))}
def rows(df,origin,split,model):
    out=[]
    for item,g in df.groupby('item_id',sort=True):
        g=g.sort_values('day');tr=g[g.day<=origin];fu=g[g.day>origin].head(H);p=forecast(model,tr.sales.to_numpy(),pd.concat([tr,fu],ignore_index=True));r=np.diff(tr.sales.to_numpy()) if len(tr)>1 else np.array([0.]);spread=max(0.,np.quantile(r,.9)-np.quantile(r,.1))
        for j,(_,x) in enumerate(fu.iterrows()):out.append({'item_id':item,'dept_id':x.dept_id,'d':x.d,'date':x.date,'split':split,'model_name':model,'y_true':x.sales,'y_pred':p[j],'p10':max(0.,p[j]-spread),'p50':p[j],'p90':p[j]+spread})
    return pd.DataFrame(out)
def run_pipeline():
    OUT.mkdir(parents=True,exist_ok=True);df=pd.read_csv(INPUT);df['day']=df.d.str[2:].astype(int);den=_den(df)
    val=pd.concat([rows(df,1885,'val',m) for m in MODELS],ignore_index=True);val.to_csv(OUT/'phase2_classical_val_forecasts.csv',index=False)
    ims=[]
    for m,g in val.groupby('model_name'):ims.append(_metrics(g,den).assign(split='val',strategy=m))
    iv=pd.concat(ims,ignore_index=True);best=iv.sort_values(['item_id','rmsse','rmse']).drop_duplicates('item_id');choice=dict(zip(best.item_id,best.strategy));sel=pd.concat([val[(val.item_id==i)&(val.model_name==m)] for i,m in choice.items()])
    sm=_metrics(sel,den).assign(split='val',strategy='classical_best_per_item')
    test=pd.concat([rows(df[df.item_id==i],1913,'test',m) for i,m in choice.items()],ignore_index=True);test.to_csv(OUT/'phase2_classical_test_forecasts.csv',index=False)
    # direct aggregate benchmarks use aggregate history and known-ahead aggregate exogenous features
    a=df.groupby('day',as_index=False).agg(sales=('sales','sum'),date=('date','first'),snap_CA=('snap_CA','mean'),has_event=('has_event','max'),sell_price=('sell_price','mean'),price_available=('price_available','mean'));a['item_id']='aggregate';a['dept_id']='aggregate';a['d']='d_'+a.day.astype(str)
    ad=[]
    for origin,sp in [(1885,'val'),(1913,'test')]:
        for m in ['ets','sarimax','seasonal_naive']:ad.append(rows(a,origin,sp,m))
    aggden={'aggregate':float(np.mean(np.diff(a[a.day<=1885].sales)**2))};bottom=[]
    for sp,part in [('val',sel),('test',test)]:bottom.append(part.groupby(['d','date'],as_index=False).agg(y_true=('y_true','sum'),y_pred=('y_pred','sum'),p10=('p10','sum'),p50=('p50','sum'),p90=('p90','sum')).assign(item_id='aggregate',dept_id='aggregate',split=sp,model_name='agg_bottom_up'))
    agg=pd.concat(ad+bottom,ignore_index=True);valsum=[{'split':'val','strategy':m,**summary(g,den)} for m,g in val.groupby('model_name')]+[{'split':'val','strategy':'classical_best_per_item',**summary(sel,den)}]+[{'split':'val','strategy':m,**summary(g,aggden)} for m,g in agg[(agg.split=='val')&(agg.model_name.isin(['ets','sarimax','agg_bottom_up']))].groupby('model_name')];pd.DataFrame(valsum).to_csv(OUT/'phase2_classical_val_metrics.csv',index=False)
    ti=_metrics(test,den).assign(split='test',strategy='classical_best_per_item')
    pd.concat([sm,ti],ignore_index=True).to_csv(OUT/'phase2_classical_item_metrics.csv',index=False)
    test_direct=agg[(agg.split=='test')&(agg.model_name=='ets')];pd.DataFrame([{'split':'test','strategy':'classical_best_per_item',**summary(test,den)},{'split':'test','strategy':'agg_bottom_up',**summary(agg[(agg.split=='test')&(agg.model_name=='agg_bottom_up')],aggden)},{'split':'test','strategy':'agg_direct',**summary(test_direct,aggden)}]).to_csv(OUT/'phase2_classical_test_metrics.csv',index=False)
    pd.DataFrame([{'split':'val','strategy':m,'selected_for_test':m in choice.values(),**summary(g,den)} for m,g in val.groupby('model_name')]+[{'split':'val','strategy':'classical_best_per_item','selected_for_test':True,**summary(sel,den)}]+[{'split':sp,'strategy':m,'selected_for_test':False,**summary(g,aggden)} for sp in ['val','test'] for m,g in agg[agg.split==sp].groupby('model_name')]).to_csv(OUT/'phase2_classical_comparison.csv',index=False)
    return val,test,pd.DataFrame({'strategy':MODELS})
