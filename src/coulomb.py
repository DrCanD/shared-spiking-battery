"""Causal charge counting: train-cell capacity and initial-V/T calibration only."""
from common import *
import argparse
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def charge_ah(x):
    x=np.asarray(x,dtype=np.float64)
    dt=np.diff(x[:,3])
    if not np.all(dt>0): raise ValueError('Time must increase')
    # Dataset convention: discharging current is negative.
    return np.r_[0.,np.cumsum(-.5*(x[:-1,1]+x[1:,1])*dt/3600.)]

def initial_features(r):
    v,i,t=np.asarray(r['x'][0,:3],dtype=np.float64)
    return [v,i,t,v*v,v*i,v*t]

def fit_counter(train):
    xx=[];yy=[];ww=[];capacities=[]
    for cell in train:
        rr=load(cell);z=read_npz(DATA_ROOT/f'{cell}_fixed1.npz')
        # Capacity is used only on fitting cells, never read from a test record.
        capacities.append(float(np.median(z['capacity']))/1000.)
        for r in rr:
            xx.append(initial_features(r));yy.append(float(r['y'][0]));ww.append(1/len(rr))
    model=make_pipeline(StandardScaler(),Ridge(alpha=1.))
    w=np.asarray(ww);w/=w.mean()
    model.fit(xx,yy,standardscaler__sample_weight=w,ridge__sample_weight=w)
    return model,float(np.median(capacities))

def prediction(model,capacity,r):
    start=float(model.predict([initial_features(r)])[0])
    return np.clip(start-100*charge_ah(r['x'])/capacity,0,100)

def main(run):
    run=Path(run);assert_run_mode(run);out=run/'coulomb';out.mkdir(exist_ok=True)
    rows=[];details=[]
    for j in [j for j in jobs(ablation=False) if j['family']=='snn' and j['seed']==42]:
        model,cap=fit_counter(j['train']);block=[]
        for cell in j['test']:
            rr=load(cell);pred=[prediction(model,cap,r) for r in rr]
            rows.append(dict(phase=j['phase'],fold=j['fold'],family='coulomb_train_calibrated',cell=cell,**metric(np.concatenate(pred),np.concatenate([r['y'] for r in rr]))))
            for r,p in zip(rr,pred):details.append(dict(phase=j['phase'],fold=j['fold'],cell=cell,record=r['record'],initial_prediction_pp=float(p[0]),initial_target_pp=float(r['y'][0]),**metric(p,r['y'])))
        dump(out/f"calibration_{j['phase']}_{j['fold']}.json",dict(train_cells=j['train'],capacity_Ah=cap,initial_features=['V','I','T','V^2','V*I','V*T'],scaler_mean=model[0].mean_.tolist(),scaler_scale=model[0].scale_.tolist(),coef=model[1].coef_.tolist(),intercept=float(model[1].intercept_),test_capacity_used=False,test_initial_soc_used=False))
    pd.DataFrame(rows).to_csv(out/'test_cells.csv',index=False)
    pd.DataFrame(details).to_csv(out/'test_records.csv',index=False)
    dump(run/'coulomb_complete.json',dict(package=package_id(),complete=True))
    print('Train-calibrated Coulomb baseline complete',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);a=ap.parse_args();main(a.run)
