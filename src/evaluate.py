"""All metrics use new labels; cell macro and pooled quantities remain distinct."""
from common import *
from models import build
import pandas as pd,argparse,importlib.util
def predict(model,rr,lo,rng,bsize=128,features=False):
    model.eval();pred=[];rates=[]
    with torch.inference_mode():
        for a in range(0,len(rr),bsize):
            block=rr[a:a+bsize];x,y,m=batch(block,lo,rng);x=torch.from_numpy(x).cuda();mask=torch.from_numpy(m).cuda()
            yy,sp=model(x,mask);yy=yy.cpu().numpy()*100
            pred.extend(yy[i,:len(r['y'])].copy() for i,r in enumerate(block))
            if features:
                assert sp is not None and sp.shape[0]==1
                rate=(sp[0]*mask[:,:,None]).sum(1)/mask.sum(1)[:,None];rates.extend(rate.cpu().numpy())
    return (pred,np.asarray(rates)) if features else pred
def cache_pred(run,job,condition,c,rr,model,state,model_hash):
    path=Path(run)/'predictions'/f"{job['id']}__{condition}__{c}.npz";path.parent.mkdir(exist_ok=True)
    if path.exists():
        z=read_npz(path)
        if str(z['model_hash'])!=model_hash or not np.array_equal(z['record'],[r['record'] for r in rr]):raise RuntimeError('Stale prediction cache: '+str(path))
        return z['pred']
    pred=np.concatenate(predict(model,rr,state['lo'],state['rng_range']))
    assert len(pred)==sum(len(r['y']) for r in rr) and np.isfinite(pred).all()
    tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,pred=pred,offsets=np.r_[0,np.cumsum([len(r['y']) for r in rr])],record=[r['record'] for r in rr],model_hash=model_hash);os.replace(tmp,path)
    return pred
def module(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/'assets'/f'{name}.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def conditions(job,mode):
    out={}
    if mode=='main':
        out['fixed1']={c:load(c) for c in job['test']}
    else:
        ds={c:load(c) for c in job['test']}
        for frac in [.25,.5]:
            out[f'restart{frac}']={}
            for c,rr in ds.items():
                out[f'restart{frac}'][c]=[]
                for r in rr:
                    k=min(int(round(frac*(len(r['y'])-1))),max(len(r['y'])-2,0));x=r['x'][k:].copy();x[:,3]-=x[0,3]
                    out[f'restart{frac}'][c].append(dict(r,x=x,y=r['y'][k:]))
        if job['phase']=='primary':
            sm=module('sensors');cells={c:([r['x'] for r in rr],[r['y'] for r in rr]) for c,rr in ds.items()}
            for name,p in sm.FinalC2Config().profiles.items():
                for draw in range(3):
                    changed,_=sm.apply_profile(cells,job['test'],p,draw)
                    out[f'{name}_d{draw}']={c:[dict(r,x=x) for r,x in zip(ds[c],changed[c][0])] for c in job['test']}
    return out
def main(run,mode='main',smoke=False):
    configure();run=Path(run);assert_run_mode(run,smoke);rows=[];group_predictions={};targets={}
    selected=jobs(ablation=None if mode=='main' else False)
    if smoke:selected=[j for j in selected if j['phase']=='primary' and j['seed']==42 and not j.get('ablation')]
    for j in selected:
        st=torch.load(run/'models'/f"{j['id']}.pt",map_location='cpu',weights_only=False) if smoke else weights(run,j)
        m,_=build(j);m.load_state_dict(st['model']);m.eval();mh=digest(run/'models'/f"{j['id']}.pt")
        fam='snn12' if j.get('ablation') else j['family']
        for cond,ds in conditions(j,mode).items():
            for c,rr in ds.items():
                if smoke:rr=rr[:3]
                pr=cache_pred(run,j,cond,c,rr,m,st,mh);y=np.concatenate([r['y'] for r in rr]);key=(j['phase'],j['fold'],fam,cond,c)
                # Accumulate ensemble sums only (bounded memory).
                if key not in group_predictions:group_predictions[key]=[np.zeros(len(pr),np.float64),0]
                group_predictions[key][0]+=pr;group_predictions[key][1]+=1;targets[key]=y
                rows.append(dict(phase=j['phase'],fold=j['fold'],family=fam,seed=str(j['seed']),condition=cond,cell=c,**metric(pr,y)))
        pd.DataFrame(rows).to_csv(run/f'{mode}_cells.partial.csv',index=False)
        del m;torch.cuda.empty_cache();print(mode,j['id'],flush=True)
    for key,(total,n) in group_predictions.items():
        if smoke:continue
        assert n==len(SEEDS)
        phase,fold,fam,cond,c=key;rows.append(dict(phase=phase,fold=fold,family=fam,seed='ensemble',condition=cond,cell=c,**metric(total/n,targets[key])))
    pd.DataFrame(rows).to_csv(run/f'{mode}_cells.csv',index=False)
    dump(run/f'{mode}_complete.json',dict(package=package_id(),rows=len(rows),complete=not smoke,smoke=smoke))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);ap.add_argument('--mode',choices=['main','robustness'],default='main');ap.add_argument('--smoke',action='store_true');a=ap.parse_args();main(a.run,a.mode,a.smoke)
