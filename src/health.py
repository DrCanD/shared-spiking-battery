from common import *
from models import build
from scipy.linalg import svd
import pandas as pd
import argparse,time
PH=package_id()
P=dict(backbones=['snn','lstm_feat','tcn_feat','tcn32_feat','random_snn'],seeds=SEEDS,endpoints_s=[120,300],ridge_alphas=[.001,.01,.1,1.,10.,100.,1000.],neural_penalty_ratios=[.01,.1,1.,10.,100.,1000.])
RUN=None;OUT=None;JOB_PHASE=None;JOB_FOLD=None
def data():
    rr=[];raw={120:[],300:[]}
    for c in CELLS:
        for r in load(c,'fixed1'):
            assert len(r['x'])>=301
            r=dict(r,x=r['x'][:301],y=r['y'][:301]);rr.append(r)
            for ep in P['endpoints_s']:
                assert abs(float(r['x'][ep,3])-ep)<.001
                x=r['x'][:ep+1,:3].astype(np.float64)
                raw[ep].append(np.r_[x[0],x[-1],x.mean(0),x.std(0),x.min(0),x.max(0)])
    return rr,{ep:np.asarray(x) for ep,x in raw.items()}

def extract(rr,fam,sd):
    path=OUT/'features'/f'{fam}_s{sd}.npz';path.parent.mkdir(exist_ok=True)
    original='snn' if fam=='random_snn' else fam
    job=next(j for j in jobs(JOB_PHASE,False) if j['fold']==JOB_FOLD and j['family']==original and j['seed']==sd)
    file=RUN/'models'/f"{job['id']}.pt"
    st=weights(RUN,job);mh=digest(file)
    if path.exists():
        z=read_npz(path);assert str(z['protocol_hash'])==PH and str(z['model_hash'])==mh and len(z['h300'])==len(rr)
        return z
    seed(sd);m,_=build(job);m.eval()
    if fam!='random_snn':m.load_state_dict(st['model'])
    captured={}
    if original!='snn':
        hook=m.inner.head.register_forward_pre_hook(lambda module,args:captured.update(h=args[0]))
    values={120:[],300:[]};qa=[];t0=time.time()
    with torch.inference_mode():
        for a in range(0,len(rr),128):
            block=rr[a:a+128];x,y,mask=batch(block,st['lo'],st['rng_range'])
            x=torch.from_numpy(x).cuda();mask=torch.from_numpy(mask).cuda()
            pred,sp=m(x,mask);h=sp[0] if original=='snn' else captured['h']
            # Evaluate each physical endpoint using only its available prefix.
            values[300].extend(h.mean(1).cpu().numpy())
            prefix_before=h[:,:121].clone();yp=pred[:,:121].clone()
            short,ssp=m(x[:,:121],mask[:,:121]);sh=ssp[0] if original=='snn' else captured['h']
            values[120].extend(sh.mean(1).cpu().numpy())
            if a==0:
                err=float((sh-prefix_before).abs().max());output_error=float((short-yp).abs().max())
                # Same-shape future intervention checks causality independently of
                # GEMM/cumsum rounding differences when sequence dimensions change.
                future_x=x.clone();future_x[:,121:]=0.37
                future_pred,future_sp=m(future_x,mask);future_h=future_sp[0] if original=='snn' else captured['h']
                future_error=float((future_h[:,:121]-prefix_before).abs().max())
                future_output_error=float((future_pred[:,:121]-yp).abs().max())
                assert future_error<1e-4 and future_output_error<1e-6,(fam,future_error,future_output_error)
                qa.append(dict(sequence_shape_hidden_difference=err,sequence_shape_output_difference_pp=100*output_error,future_intervention_hidden_max=future_error,future_intervention_output_max_fraction=future_output_error,endpoint_features_evaluated_separately=True))
    if original!='snn':hook.remove()
    result={f'h{ep}':np.asarray(v,dtype=np.float64) for ep,v in values.items()}
    result.update(protocol_hash=np.asarray(PH),model_hash=np.asarray(mh))
    np.savez_compressed(path,**result)
    dump(path.with_suffix('.qa.json'),dict(family=fam,seed=sd,seconds=time.time()-t0,prefix_checks=qa,hidden_dimension=int(result['h300'].shape[1]),random_initialization=fam=='random_snn'))
    print('Features',fam,sd,'seconds',round(time.time()-t0,1),flush=True)
    del m;torch.cuda.empty_cache();return result

def cell_rmse(y,p,cells):
    return {str(c):float(np.sqrt(np.mean((y[cells==c]-p[cells==c])**2))) for c in sorted(set(cells))}

def fit_prepare(x,y,cells,nraw,ratio):
    w=np.array([1/np.sum(cells==c) for c in cells]);w/=w.mean()
    mu=np.average(x,axis=0,weights=w);sd=np.sqrt(np.average((x-mu)**2,axis=0,weights=w))
    active=sd>1e-12;scale=sd.copy()
    for a,b in [(0,nraw),(nraw,x.shape[1])]:
        if b>a:scale[a:b]=np.maximum(sd[a:b],max(float(sd[a:b].max())*1e-6,1e-12))
    scale[nraw:]*=np.sqrt(ratio)
    design=(x[:,active]-mu[active])/scale[active]
    ym=np.average(y,weights=w);u,s,vt=svd(design*np.sqrt(w[:,None]),full_matrices=False)
    return mu,scale,active,float(ym),s,vt,u.T@((y-ym)*np.sqrt(w))

def solve(f,alpha):
    mu,scale,active,ym,s,vt,rhs=f;coef=np.zeros(len(mu))
    coef[active]=(vt.T@(s/(s*s+alpha)*rhs))/scale[active]
    return coef,float(ym-coef@mu)

def run_fold(run,job):
    global RUN,OUT,JOB_PHASE,JOB_FOLD
    configure();RUN=Path(run);JOB_PHASE=job['phase'];JOB_FOLD=job['fold']
    OUT=RUN/'health'/f'{JOB_PHASE}_f{JOB_FOLD}';OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'complete.json').exists():
        assert json.loads((OUT/'complete.json').read_text())['protocol_hash']==PH
        return
    P.update(fitting_cells=job['train'],validation_cells=job['validation'],test_cells=job['test'])
    rr,raw=data();c=np.asarray([r['cell'] for r in rr]);y=np.asarray([r['soh'] for r in rr])
    tr=np.isin(c,P['fitting_cells']);va=np.isin(c,P['validation_cells']);te=np.isin(c,P['test_cells'])
    assert not np.any(tr&va) and not np.any(tr&te) and not np.any(va&te) and np.all(tr|va|te)
    families=P['backbones'];seeds=P['seeds']
    representations={(fam,sd):extract(rr,fam,sd) for fam in families for sd in seeds}
    candidates={};search=[];decisions=[]
    # All validation-based choices are written before any new test prediction is computed.
    for ep in P['endpoints_s']:
        for fam in ['sensor_only']+families:
            for kind in (['sensor_only'] if fam=='sensor_only' else ['hidden_only','sensor_plus_hidden']):
                pairs=[(ratio,alpha) for ratio in ([1.] if kind!='sensor_plus_hidden' else P['neural_penalty_ratios']) for alpha in P['ridge_alphas']]
                for sd in (seeds if fam!='sensor_only' else [42]):
                    x=raw[ep] if kind=='sensor_only' else representations[fam,sd][f'h{ep}']
                    if kind=='sensor_plus_hidden':x=np.c_[raw[ep],x]
                    nraw=18 if kind in ['sensor_only','sensor_plus_hidden'] else 0
                    for ratio in sorted(set(p[0] for p in pairs)):
                        fit=fit_prepare(x[tr],y[tr],c[tr],nraw,ratio)
                        for alpha in P['ridge_alphas']:
                            coef,bias=solve(fit,alpha);pv=x[va]@coef+bias;score=np.mean(list(cell_rmse(y[va],pv,c[va]).values()))
                            candidates[ep,fam,kind,sd,ratio,alpha]=(coef,bias)
                            search.append(dict(endpoint=ep,backbone=fam,head=kind,seed=sd,ratio=ratio,alpha=alpha,val_rmse=float(score)))
                sf=pd.DataFrame(search);g=sf[(sf.endpoint==ep)&(sf.backbone==fam)&(sf['head']==kind)]
                best=g.groupby(['ratio','alpha']).val_rmse.mean().sort_values(kind='stable').index[0]
                decisions.append(dict(endpoint=ep,backbone=fam,head=kind,ratio=float(best[0]),alpha=float(best[1]),val_rmse=float(g[(g.ratio==best[0])&(g.alpha==best[1])].val_rmse.mean())))
    pd.DataFrame(search).to_csv(OUT/'validation_search.csv',index=False)
    adoption=[]
    for ep in P['endpoints_s']:
        raw_choice=next(d for d in decisions if d['endpoint']==ep and d['backbone']=='sensor_only')
        rc,rb=candidates[ep,'sensor_only','sensor_only',42,raw_choice['ratio'],raw_choice['alpha']]
        raw_errors=cell_rmse(y[va],raw[ep][va]@rc+rb,c[va])
        for fam in families:
            d=next(d for d in decisions if d['endpoint']==ep and d['backbone']==fam and d['head']=='sensor_plus_hidden')
            gain=raw_choice['val_rmse']-d['val_rmse'];worst=-float('inf')
            for sd in seeds:
                x=np.c_[raw[ep],representations[fam,sd][f'h{ep}']]
                co,bi=candidates[ep,fam,'sensor_plus_hidden',sd,d['ratio'],d['alpha']]
                errors=cell_rmse(y[va],x[va]@co+bi,c[va])
                worst=max(worst,max(errors[cell]-raw_errors[cell] for cell in errors))
            adoption.append(dict(endpoint=ep,backbone=fam,selected='sensor_plus_hidden' if gain>=.02 and worst<=.2 else 'sensor_only',validation_gain_pp=gain,worst_cell_seed_regression_pp=worst))
    dump(OUT/'selection_lock.json',dict(protocol_hash=PH,decisions=decisions,adoption=adoption,head_test_predictions_computed=False))
    rows=[];predictions=[]
    for d in decisions:
        ep,fam,kind=d['endpoint'],d['backbone'],d['head']
        for sd in (seeds if fam!='sensor_only' else [42]):
            x=raw[ep] if kind=='sensor_only' else representations[fam,sd][f'h{ep}']
            if kind=='sensor_plus_hidden':x=np.c_[raw[ep],x]
            coef,bias=candidates[ep,fam,kind,sd,d['ratio'],d['alpha']];pr=x[te]@coef+bias
            hp=OUT/'heads';hp.mkdir(exist_ok=True)
            np.savez_compressed(hp/f'{fam}_s{sd}_{ep}_{kind}.npz',coef=coef,intercept=bias,head=kind,backbone=fam,alpha=d['alpha'],ratio=d['ratio'])
            for cell in P['test_cells']:
                m=c[te]==cell;rows.append(dict(endpoint=ep,backbone=fam,head=kind,seed=sd,cell=cell,**metric(pr[m],y[te][m])))
            for r,t,pred in zip(np.asarray(rr,dtype=object)[te],y[te],pr):predictions.append(dict(endpoint=ep,backbone=fam,head=kind,seed=sd,cell=r['cell'],record=r['record'],target=float(t),prediction=float(pred)))
    df=pd.DataFrame(rows);df.to_csv(OUT/'test_cells.csv',index=False);pd.DataFrame(predictions).to_csv(OUT/'test_predictions.csv',index=False)
    summary=df.groupby(['endpoint','backbone','head','seed']).rmse.mean().groupby(['endpoint','backbone','head']).agg(['mean','std']).fillna(0).reset_index()
    summary.to_csv(OUT/'summary.csv',index=False)
    selected=[]
    for d in adoption:
        if d['selected']=='sensor_only':
            g=df[(df.endpoint==d['endpoint'])&(df.backbone=='sensor_only')].copy()
            g=pd.concat([g.assign(seed=s) for s in seeds],ignore_index=True)
        else:g=df[(df.endpoint==d['endpoint'])&(df.backbone==d['backbone'])&(df['head']=='sensor_plus_hidden')].copy()
        g['backbone']=d['backbone'];g['head']='selected';g['actual_head']=d['selected'];selected.append(g)
    pd.concat(selected,ignore_index=True).to_csv(OUT/'selected_test_cells.csv',index=False)
    dump(OUT/'complete.json',dict(protocol_hash=PH,complete=True,phase=JOB_PHASE,fold=JOB_FOLD,environment=environment()))
    print(summary.to_string(index=False),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);ap.add_argument('--phase',choices=['all','primary','cv'],default='all');a=ap.parse_args()
    assert_run_mode(a.run)
    chosen=[j for j in jobs(None if a.phase=='all' else a.phase,False) if j['family']=='snn' and j['seed']==42]
    for j in chosen:run_fold(a.run,j)
    if a.phase=='all':dump(Path(a.run)/'health_complete.json',dict(package=package_id(),complete=True,folds=len(chosen),sample_interval_s=1,physical_fpga_validation=False))
