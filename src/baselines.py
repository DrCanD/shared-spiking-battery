from common import *
from evaluate import module
import pandas as pd,argparse
def main(run,smoke=False):
    run=Path(run);assert_run_mode(run,smoke);run.mkdir(parents=True,exist_ok=True);b=module('baselines');b.SMOKE=smoke
    ds={c:load(c) for c in CELLS}
    if smoke:ds={c:[dict(r,x=r['x'][::20],y=r['y'][::20]) for r in rr[:3]] for c,rr in ds.items()};b.fc3.gbm_train_samples=1000
    cells={c:([r['x'] for r in rr],[r['y'] for r in rr]) for c,rr in ds.items()};rows=[]
    for j in [j for j in jobs(ablation=False) if j['family']=='snn' and j['seed']==42]:
        for f in ['time_prior','gbm_VIT','gbm_VITt']:
            dest=run/'baseline_cache'/f"{j['phase']}_{j['fold']}_{f}.json";dest.parent.mkdir(exist_ok=True)
            if dest.exists():block=json.loads(dest.read_text());rows+=block;continue
            m=b.TimePrior() if f=='time_prior' else b.GBM([0,1,2] if f=='gbm_VIT' else [0,1,2,3]);m.fit(cells,j['train']);block=[]
            for c in j['test']:
                pr=np.concatenate([m.predict(r['x']) for r in ds[c]]);y=np.concatenate([r['y'] for r in ds[c]])
                block.append(dict(phase=j['phase'],fold=j['fold'],family=f,cell=c,**metric(pr,y)))
            dump(dest,block);rows+=block;print('Baseline',j['phase'],j['fold'],f,flush=True)
        if smoke:break
    pd.DataFrame(rows).to_csv(run/'baseline_cells.csv',index=False);dump(run/'baselines_complete.json',dict(package=package_id(),complete=not smoke,smoke=smoke))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);ap.add_argument('--smoke',action='store_true');a=ap.parse_args();main(a.run,a.smoke)
