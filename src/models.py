"""Portable, definitions-only reconstruction of the archived architectures."""
import ast,sys,types
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
def setup():
    mod=types.ModuleType('archived_model');sys.modules[mod.__name__]=mod
    ns=mod.__dict__;ns.update(PROJECT=ROOT,ON_COLAB=False)
    def run(f):exec(compile((ROOT/'assets'/f).read_text(encoding='utf-8'),f,'exec'),ns)
    run('pipeline.py');ns['SNN_MODES']=('static','diagonal','full','rath_regime','rath_learned')
    ns.update(FS=ns['_FastSigmoid'].apply,FS_=ns['_FastSigmoid'].apply,_sig_=torch.sigmoid,_sp_=torch.nn.functional.softplus,_sig=torch.sigmoid,_sp=torch.nn.functional.softplus)
    run('neuron.py');ns.update(_NIGHT_BACKBONES={'nslif':ns['_NSLIF_N']},_NIGHT_PREV_BUILD=ns['build_model'],night=types.SimpleNamespace(smoke=False))
    run('night.py');ns['build_model']=ns['_night_build'];ns['_BUILD_ORIG_FA']=ns['build_model'];ns['_DEF']=ns['make_locked_cfg']()
    run('front.py');ns['build_model']=ns['_fa_build']
    for n in ast.parse((ROOT/'assets/encoder.py').read_text(encoding='utf-8')).body:
        if isinstance(n,ast.Assign) and all(isinstance(t,ast.Name) for t in n.targets):
            try:exec(compile(ast.Module(body=[n],type_ignores=[]),'encoder assignment','exec'),ns)
            except NameError:pass
        elif isinstance(n,(ast.FunctionDef,ast.ClassDef)):exec(compile(ast.Module(body=[n],type_ignores=[]),'encoder definition','exec'),ns)
    ns['build_model']=ns['_enc_build']
    return ns
NS=None
def namespace():
    global NS
    if NS is None:NS=setup()
    return NS
def build(job,device='cuda',fast=True):
    ns=namespace();p=dict(job['params'])
    for key in ['lp','cb2','cb3','ro1','ro2','ro3','beta']:
        if key in p:p[key]=float(p[key])**0.5
    ns['_FastSigmoid'].scale=float(p.get('sg_slope',25.))
    cfg,name=ns['make_cfg'](job['family'],p);cfg.device=device
    cfg.deriv_horizons=tuple(2*int(h) for h in cfg.deriv_horizons)
    model=ns['build_model'](name,cfg,4).to(device)
    for part in model.modules():
        if hasattr(part,'cou_scale'):part.cou_scale*=2
        if isinstance(part,torch.nn.Conv1d):
            part.dilation=tuple(2*v for v in part.dilation);part.padding=tuple(2*v for v in part.padding)
        if type(part).__name__=='_Chomp':part.c*=2
    if fast and job['family']=='snn' and device=='cuda':
        from fused_snn import accelerate
        model=accelerate(model,p['sg_slope'])
    return model,cfg
