"""Five primary-split SoH-trained SNNs; two causal endpoints, no SoC loss.

The temporal architecture is unchanged. A temporary differentiable linear
head supervises mean spike features; final heads use the same weighted ridge
protocol as the shared backbone. No test-based epoch/head selection.
"""
from common import *
from models import build
from train import rng_state,restore
import argparse,math,time
import pandas as pd
import health

ENDPOINTS=(120,300)

def rows_and_raw(cells):
    rr=[dict(r,x=r['x'][:301],y=r['y'][:301]) for c in cells for r in load(c)]
    raw={}
    for ep in ENDPOINTS:
        raw[ep]=np.asarray([np.r_[x[0],x[-1],x.mean(0),x.std(0),x.min(0),x.max(0)] for r in rr for x in [r['x'][:ep+1,:3].astype(np.float64)]])
    return rr,raw

class Specialist(torch.nn.Module):
    def __init__(self,job,mu,scale,ym,fast=True,device='cuda'):
        super().__init__();self.backbone,self.cfg=build(job,device=device,fast=fast)
        for p in self.backbone.ro_out.parameters():p.requires_grad_(False)
        self.heads=torch.nn.ModuleList([torch.nn.Linear(146,1) for _ in ENDPOINTS]).to(device)
        self.register_buffer('raw_mu',torch.as_tensor(mu,dtype=torch.float32,device=device))
        self.register_buffer('raw_scale',torch.as_tensor(scale,dtype=torch.float32,device=device))
        for h in self.heads:
            torch.nn.init.normal_(h.weight,std=.01);torch.nn.init.constant_(h.bias,float(ym))

    def forward(self,x,mask,raw):
        _,sp=self.backbone(x,mask)
        return torch.stack([self.heads[k](torch.cat([(raw[:,k]-self.raw_mu[k])/self.raw_scale[k],sp[0,:,:ep+1].mean(1)],1)).squeeze(1) for k,ep in enumerate(ENDPOINTS)],1)

def signature(job,smoke):
    return identity(dict(job,task='separate_soh',training='two-prefix-cell-weighted-mse',epochs=140),smoke)

def train_one(job,out,smoke=False,stop_after=None):
    out=Path(out);sd=job['seed'];ck=out/'checkpoints'/f'specialist_s{sd}.pt';final=out/'models'/f'specialist_s{sd}.pt'
    sig=signature(job,smoke);E=2 if smoke else 140;B=8 if smoke else 128
    if final.exists():
        st=torch.load(final,map_location='cpu',weights_only=False)
        assert st['signature']==sig and st['epoch']==E
        return
    seed(sd);rr,raw=rows_and_raw(job['train'])
    if smoke:rr=rr[:16];raw={ep:v[:16] for ep,v in raw.items()}
    c=np.asarray([r['cell'] for r in rr]);w=np.asarray([1/np.sum(c==v) for v in c]);w/=w.mean()
    raw=np.stack([raw[ep] for ep in ENDPOINTS],1)
    mu=np.average(raw,axis=0,weights=w);scale=np.sqrt(np.average((raw-mu)**2,axis=0,weights=w));scale=np.maximum(scale,1e-6)
    target=np.asarray([r['soh']/100 for r in rr]);ym=float(np.average(target,weights=w))
    lo,rng=normalization(job['train']);xx,_,mm=batch(rr,lo,rng,steps=301)
    xx,mm,raw,yy,ww=[torch.as_tensor(v,dtype=torch.float32,device='cuda') for v in [xx,mm,raw,target,w]]
    model=Specialist(job,mu,scale,ym);model.train()
    pars=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW([{'params':[p for p in pars if p.ndim>1],'weight_decay':job['params']['wd']},{'params':[p for p in pars if p.ndim<=1],'weight_decay':0.}],lr=job['params']['lr'])
    W=7;sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda ep:(ep+1)/W if ep<W else .5*(1+math.cos(math.pi*min(1.,(ep-W)/max(1,E-W)))))
    gen=torch.Generator().manual_seed(sd);start=0;history=[];saved=None
    if ck.exists():
        saved=torch.load(ck,map_location='cpu',weights_only=False);assert saved['signature']==sig
        model.load_state_dict(saved['model']);opt.load_state_dict(saved['opt']);sched.load_state_dict(saved['sched']);gen.set_state(saved['generator']);start=saved['epoch'];history=saved['history']
    keep=saved['rng'] if saved else rng_state()
    sx=torch.zeros(B,301,4,device='cuda');sm=torch.ones(B,301,device='cuda');sr=torch.zeros(B,2,18,device='cuda');sy=torch.zeros(B,device='cuda');sw=torch.ones(B,device='cuda')
    def loss_fn():return (((model(sx,sm,sr)-sy[:,None])**2).mean(1)*sw).sum()/B
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):opt.zero_grad(set_to_none=True);loss_fn().backward()
    torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize();opt.zero_grad(set_to_none=True)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        loss=loss_fn();loss.backward();torch.nn.utils.clip_grad_norm_(pars,model.cfg.grad_clip)
    restore(keep);t0=time.time();state=saved
    initial={k:v.detach().cpu().clone() for k,v in model.backbone.state_dict().items() if k.startswith(('syn.','neu.'))}
    for ep in range(start,E):
        order=torch.randperm(len(rr),generator=gen);total=0.;steps=0
        for a in range(0,len(rr),B):
            ix=order[a:a+B].cuda();n=len(ix);sx.zero_();sm.zero_();sr.zero_();sy.zero_();sw.zero_()
            sx[:n].copy_(xx[ix]);sm[:n].copy_(mm[ix]);sr[:n].copy_(raw[ix]);sy[:n].copy_(yy[ix]);sw[:n].copy_(ww[ix])
            graph.replay()
            if not bool(torch.isfinite(loss)) or any(not bool(torch.isfinite(p.grad).all()) for p in pars if p.grad is not None):raise FloatingPointError('Non-finite specialist training')
            opt.step();total+=float(loss);steps+=1
        sched.step();history.append(dict(epoch=ep+1,loss=total/steps))
        state=dict(signature=sig,epoch=ep+1,job=job,smoke=smoke,model=model.state_dict(),opt=opt.state_dict(),sched=sched.state_dict(),generator=gen.get_state(),rng=rng_state(),history=history,lo=lo,rng_range=rng,raw_mu=mu,raw_scale=scale,target_mean=ym,environment=environment())
        save(ck,state)
        if ep==start or (ep+1)%5==0:print(f'SoH specialist seed {sd}: {ep+1}/{E}, loss={total/steps:.7f}, {time.time()-t0:.0f}s',flush=True)
        if (out.parent/'STOP').exists() or (stop_after is not None and ep+1>=stop_after):return
    if start<E:
        assert any(not torch.equal(v,model.backbone.state_dict()[k].detach().cpu()) for k,v in initial.items()),'No temporal parameters changed'
    for k in ('opt','sched','generator','rng'):state.pop(k,None)
    save(final,state)

def extract(run,job,smoke=False):
    st=torch.load(Path(run)/'models'/f"specialist_s{job['seed']}.pt",map_location='cpu',weights_only=False)
    assert st['signature']==signature(job,smoke) and not st.get('smoke')
    model=Specialist(job,st['raw_mu'],st['raw_scale'],st['target_mean']);model.load_state_dict(st['model']);model.eval()
    rr,raw=rows_and_raw(CELLS);out={ep:[] for ep in ENDPOINTS}
    with torch.inference_mode():
        for a in range(0,len(rr),128):
            xx,_,mm=batch(rr[a:a+128],st['lo'],st['rng_range'],steps=301);xx=torch.from_numpy(xx).cuda();mm=torch.from_numpy(mm).cuda()
            for ep in ENDPOINTS:
                _,sp=model.backbone(xx[:,:ep+1],mm[:,:ep+1]);out[ep].extend(sp[0].mean(1).cpu().numpy())
    return rr,raw,{ep:np.asarray(v) for ep,v in out.items()}

def evaluate(run,js):
    out=Path(run)/'separate_soh';all_candidates={};search=[];features={}
    for j in js:
        rr,raw,h=extract(out,j);features[j['seed']]=h
    cells=np.asarray([r['cell'] for r in rr]);y=np.asarray([r['soh'] for r in rr]);j=js[0]
    tr=np.isin(cells,j['train']);va=np.isin(cells,j['validation']);te=np.isin(cells,j['test'])
    for ep in ENDPOINTS:
        for sd in SEEDS:
            x=np.c_[raw[ep],features[sd][ep]]
            for ratio in health.P['neural_penalty_ratios']:
                fit=health.fit_prepare(x[tr],y[tr],cells[tr],18,ratio)
                for alpha in health.P['ridge_alphas']:
                    co,bi=health.solve(fit,alpha);score=np.mean(list(health.cell_rmse(y[va],x[va]@co+bi,cells[va]).values()))
                    all_candidates[ep,sd,ratio,alpha]=(co,bi);search.append(dict(endpoint=ep,seed=sd,ratio=ratio,alpha=alpha,val_rmse=float(score)))
    search=pd.DataFrame(search);search.to_csv(out/'validation_search.csv',index=False);decisions=[]
    for ep in ENDPOINTS:
        ratio,alpha=search[search.endpoint==ep].groupby(['ratio','alpha']).val_rmse.mean().sort_values(kind='stable').index[0]
        decisions.append(dict(endpoint=ep,ratio=float(ratio),alpha=float(alpha)))
    dump(out/'selection_lock.json',dict(decisions=decisions,test_predictions_computed=False,scope='primary split only; no CV equivalence claim'))
    rows=[];predictions=[]
    for d in decisions:
        ep=d['endpoint']
        for sd in SEEDS:
            x=np.c_[raw[ep],features[sd][ep]];co,bi=all_candidates[ep,sd,d['ratio'],d['alpha']];pr=x[te]@co+bi
            hp=out/'heads';hp.mkdir(exist_ok=True);np.savez_compressed(hp/f'specialist_s{sd}_{ep}.npz',coef=co,intercept=bi)
            for c in j['test']:
                m=cells[te]==c;rows.append(dict(endpoint=ep,backbone='soh_specialist',head='sensor_plus_hidden',seed=sd,cell=c,**metric(pr[m],y[te][m])))
            for r,t,p in zip(np.asarray(rr,dtype=object)[te],y[te],pr):predictions.append(dict(endpoint=ep,seed=sd,cell=r['cell'],record=r['record'],target=float(t),prediction=float(p)))
    pd.DataFrame(rows).to_csv(out/'test_cells.csv',index=False);pd.DataFrame(predictions).to_csv(out/'test_predictions.csv',index=False)
    dump(Path(run)/'specialist_complete.json',dict(package=package_id(),complete=True,training_jobs=5,scope='primary only',hardware_measured=False))

def main(run):
    configure();run=Path(run);assert_run_mode(run);js=[j for j in jobs('primary',False) if j['family']=='snn']
    for j in js:
        train_one(j,run/'separate_soh');torch.cuda.empty_cache()
        if (run/'STOP').exists():return
    evaluate(run,js)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);a=ap.parse_args();main(a.run)
