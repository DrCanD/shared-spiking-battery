import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('OMP_NUM_THREADS','4')
from pathlib import Path
import json,hashlib,platform,sys,random,importlib.metadata
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
DATASET=os.environ.get('BATTERY_DATASET','main')
if DATASET not in ('main','nasa'):raise ValueError('Unknown dataset')
DATA_ROOT=ROOT/('data' if DATASET=='main' else 'external/nasa/data')
MANIFEST=json.loads((ROOT/('protocol/experiment_manifest.json' if DATASET=='main' else 'external/nasa/experiment_manifest.json')).read_text())
SEEDS=MANIFEST['seeds'];TEST=MANIFEST['primary_cells']
CELLS=sorted(p.name.split('_')[0] for p in DATA_ROOT.glob('*_fixed1.npz'))
def dump(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8');os.replace(tmp,path)
def save(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');torch.save(obj,tmp);os.replace(tmp,path)
def read_npz(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def load(cid,protocol='fixed1'):
    z=read_npz(DATA_ROOT/f'{cid}_{protocol}.npz')
    return [dict(x=z['x'][a:b],y=z['y'][a:b],record=int(z['record'][i]),soh=float(z['soh'][i]),cell=cid) for i,(a,b) in enumerate(zip(z['offsets'][:-1],z['offsets'][1:]))]
def normalization(train):
    mm=[(r['x'].min(0),r['x'].max(0)) for c in train for r in load(c)]
    lo=np.stack([v[0] for v in mm]).min(0);hi=np.stack([v[1] for v in mm]).max(0)
    bounds={0:(2.5,4.2),2:(0,60),3:(0,1200)} if DATASET=='main' else {0:(2.5,4.3),2:(0,60),3:(0,7200)}
    for k,(a,b) in bounds.items():lo[k]=a;hi[k]=b
    return lo,np.maximum(hi-lo,1e-8)
def batch(rr,lo,rng,steps=None,size=None):
    n=steps or max(len(r['y']) for r in rr);b=size or len(rr)
    x=np.zeros((b,n,4),np.float32);y=np.zeros((b,n),np.float32);m=np.zeros_like(y)
    for i,r in enumerate(rr):
        t=len(r['y']);assert t<=n
        x[i,:t]=np.clip((r['x']-lo)/rng,0,1);y[i,:t]=r['y']/100.;m[i,:t]=1
    return x,y,m
def seed(s):
    random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s)
def configure():
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True,warn_only=True)
def environment():
    libraries={}
    for name in ['pandas','scipy','scikit-learn','matplotlib','cupy-cuda11x','cupy-cuda12x','cupy-cuda13x']:
        try:libraries[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:pass
    return dict(dataset=DATASET,python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),numpy=np.__version__,libraries=libraries,platform=platform.platform(),gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU',compute_capability=list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None)
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def package_id():
    p=ROOT/'SHA256SUMS.json'
    base=digest(p) if p.exists() else 'development'
    return base if DATASET=='main' else base+':'+DATASET
def identity(job,smoke=False):
    return hashlib.sha256(json.dumps(dict(package=package_id(),job=job,smoke=smoke),sort_keys=True).encode()).hexdigest()
def weights(run,job):
    p=Path(run)/'models'/f"{job['id']}.pt"
    state=torch.load(p,map_location='cpu',weights_only=False)
    if state['signature']!=identity(job) or state['epoch']!=job['params']['epochs'] or state.get('smoke'):
        raise RuntimeError(f'Incomplete, altered or smoke model: {p}')
    return state
def assert_run_mode(run,smoke=False):
    p=Path(run)/'run_identity.json'
    if not p.exists() or json.loads(p.read_text())!=dict(package=package_id(),smoke=smoke):
        raise RuntimeError('Run directory does not match this package and requested full/smoke mode.')
def jobs(phase=None,ablation=None):
    return [j for j in MANIFEST['jobs'] if (phase is None or j['phase']==phase) and (ablation is None or bool(j.get('ablation'))==ablation)]
def metric(pred,target):
    e=np.asarray(pred,dtype=np.float64)-np.asarray(target,dtype=np.float64)
    assert len(e)>0 and np.isfinite(e).all()
    return dict(n=int(e.size),rmse=float(np.sqrt(np.mean(e*e))),mae=float(np.mean(abs(e))),bias=float(e.mean()),p95ae=float(np.percentile(abs(e),95)),above5=float(np.mean(abs(e)>5)*100))
