"""Frozen 150-job experiment, fp32, final epochs, atomic epoch checkpoints."""
from common import *
from models import build,namespace
import argparse,time,math,copy
def rng_state():
    return dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),numpy=np.random.get_state(),python=random.getstate())
def restore(r):
    torch.set_rng_state(r['cpu']);torch.cuda.set_rng_state(r['cuda']);np.random.set_state(r['numpy']);random.setstate(r['python'])
def run_job(job,out,smoke=False,engine='graph',stop_after=None):
    out=Path(out);p=job['params'];sig=identity(job,smoke);ck=out/'checkpoints'/f"{job['id']}.pt";final=out/'models'/f"{job['id']}.pt"
    E=2 if smoke else int(p['epochs']);B=8 if smoke else int(p['batch']);T=int(MANIFEST['max_steps'])
    if final.exists():
        st=torch.load(final,map_location='cpu',weights_only=False)
        if st['signature']!=sig or st['epoch']!=E:raise RuntimeError('Refusing mismatched finished job '+str(final))
        print('Already complete:',job['id'],flush=True);return
    seed(job['seed']);model,cfg=build(job,fast=engine!='torch');model.train()
    lo,rng=normalization(job['train']);rr=[r for c in job['train'] for r in load(c)]
    if smoke:rr=rr[:16]
    xx,yy,mm=[torch.from_numpy(a).cuda() for a in batch(rr,lo,rng,steps=T)]
    opt=torch.optim.AdamW([{'params':[q for q in model.parameters() if q.ndim>1],'weight_decay':p['wd']},{'params':[q for q in model.parameters() if q.ndim<=1],'weight_decay':0.}],lr=p['lr'])
    W=max(1,int(p['warmup']));sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda ep:(ep+1)/W if ep<W else .5*(1+math.cos(math.pi*min(1.,(ep-W)/max(1,E-W)))))
    g=torch.Generator().manual_seed(job['seed']);start=0;history=[];envs=[environment()];initial={n:v.detach().cpu().clone() for n,v in model.state_dict().items()}
    saved=None
    if ck.exists():
        saved=torch.load(ck,map_location='cpu',weights_only=False)
        if saved['signature']!=sig or saved['engine']!=engine:raise RuntimeError('Checkpoint protocol/engine mismatch. Use the original engine or a separate run directory.')
        model.load_state_dict(saved['model']);opt.load_state_dict(saved['opt']);sched.load_state_dict(saved['sched']);g.set_state(saved['generator'])
        start=saved['epoch'];history=saved['history'];envs=saved['environments']+[environment()]
    # Warm-up and capture have no optimizer step. Restore the RNG after them.
    keep=saved['rng'] if saved else rng_state()
    sx=torch.zeros((B,T,4),device='cuda');sy=torch.zeros((B,T),device='cuda');sm=torch.ones_like(sy)
    if engine=='graph':
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                opt.zero_grad(set_to_none=True);loss=namespace()['masked_mse'](model(sx,sm)[0],sy,sm);loss.backward()
        torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize();opt.zero_grad(set_to_none=True)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            loss=namespace()['masked_mse'](model(sx,sm)[0],sy,sm);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),cfg.grad_clip)
    restore(keep)
    t0=time.time();state=saved
    for ep in range(start,E):
        order=torch.randperm(len(rr),generator=g);total=0.;nb=0
        for a in range(0,len(rr),B):
            ix=order[a:a+B].cuda();n=len(ix);sx.zero_();sy.zero_();sm.zero_();sx[:n].copy_(xx[ix]);sy[:n].copy_(yy[ix]);sm[:n].copy_(mm[ix])
            if engine=='graph':graph.replay()
            else:
                opt.zero_grad(set_to_none=True);loss=namespace()['masked_mse'](model(sx,sm)[0],sy,sm);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),cfg.grad_clip)
            lv=float(loss)
            if not math.isfinite(lv) or any(not bool(torch.isfinite(q.grad).all()) for q in model.parameters() if q.grad is not None):
                raise FloatingPointError(f'Non-finite training at {job["id"]}, epoch {ep+1}; previous checkpoint preserved.')
            opt.step();total+=lv;nb+=1
        sched.step();history.append(dict(epoch=ep+1,train_mse_fraction=total/nb,lr=opt.param_groups[0]['lr']))
        state=dict(signature=sig,job=job,epoch=ep+1,engine=engine,smoke=smoke,model=model.state_dict(),opt=opt.state_dict(),sched=sched.state_dict(),generator=g.get_state(),rng=rng_state(),history=history,environments=envs,lo=lo,rng_range=rng)
        save(ck,state)
        dump(out/'progress'/f"{job['id']}.json",dict(job=job['id'],epoch=ep+1,epochs=E,train_loss=total/nb,seconds_this_session=time.time()-t0,smoke=smoke))
        if (ep+1)%5==0 or smoke or ep==start:print(f"{job['id']}: {ep+1}/{E}, loss={total/nb:.7f}, elapsed={time.time()-t0:.1f}s",flush=True)
        if (out/'STOP').exists() or (stop_after is not None and ep+1>=stop_after):return
    state.pop('opt');state.pop('sched');state.pop('rng');state.pop('generator')
    state['parameters_changed']=any(not torch.equal(initial[n],v.detach().cpu()) for n,v in model.state_dict().items())
    if not state['parameters_changed']:raise RuntimeError('Training did not change any model parameters')
    save(final,state);print('Finished:',job['id'],flush=True)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--phase',choices=['all','primary','cv'],default='all');ap.add_argument('--smoke',action='store_true');ap.add_argument('--engine',choices=['graph','eager','torch'],default='graph');ap.add_argument('--job');a=ap.parse_args()
    configure()
    if not torch.cuda.is_available():raise RuntimeError('Select a CUDA GPU runtime before training.')
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    mode=dict(package=package_id(),smoke=a.smoke)
    if (out/'run_identity.json').exists() and json.loads((out/'run_identity.json').read_text())!=mode:raise RuntimeError('Run directory belongs to a different package or smoke mode.')
    dump(out/'run_identity.json',mode)
    selected=jobs(None if a.phase=='all' else a.phase)
    if a.smoke:selected=[j for j in selected if j['phase']=='primary' and j['seed']==42 and not j.get('ablation')]
    if a.job:selected=[j for j in selected if j['id']==a.job]
    if not selected:raise ValueError('No matching jobs')
    for j in selected:
        if (out/'STOP').exists():print('STOP file present. Remove it to continue.');break
        run_job(j,out,a.smoke,a.engine);torch.cuda.empty_cache()
if __name__=='__main__':main()
