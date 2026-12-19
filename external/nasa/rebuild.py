"""Prepare independent NASA cohort; no model predictions are examined here."""
from pathlib import Path
import numpy as np,json,hashlib,copy
from scipy.io import loadmat
import argparse
ap=argparse.ArgumentParser();ap.add_argument('--raw',required=True);ap.add_argument('--out',required=True);a=ap.parse_args()
PKG=Path(__file__).resolve().parents[2];SRC=Path(a.raw);OUT=Path(a.out)
CELLS=['B0005','B0006','B0007','B0018']

def main():
    (OUT/'data').mkdir(parents=True,exist_ok=True);audit=[];maximum=0;excluded=[]
    for cell in CELLS:
        data=loadmat(SRC/f'{cell}.mat',simplify_cells=True)[cell]['cycle'];records=[]
        for idx,cycle in enumerate(data):
            if cycle['type']!='discharge':continue
            d=cycle['data'];t=np.asarray(d['Time'],float);v=np.asarray(d['Voltage_measured'],float);i=np.asarray(d['Current_measured'],float);temp=np.asarray(d['Temperature_measured'],float);cap=float(d['Capacity'])
            if not all(np.isfinite(a).all() for a in [t,v,i,temp]) or not np.isfinite(cap) or cap<=0:raise ValueError((cell,idx,'nonfinite'))
            if np.any(np.diff(t)<=0):raise ValueError((cell,idx,'nonmonotonic time'))
            t=t-t[0]
            # Published Capacity is to 2.7 V. All cells use that same endpoint,
            # even when the experimental deep-discharge cutoff was lower.
            cross=np.flatnonzero(v<=2.7)
            if not len(cross):excluded.append(dict(cell=cell,record=idx,reason='no measured 2.7 V crossing'));continue
            end=int(cross[0])
            if end==0 or t[end]<300:excluded.append(dict(cell=cell,record=idx,reason='less than 300 s before 2.7 V'));continue
            # Interpolate the threshold crossing in native time; no extrapolation.
            stop=t[end-1]+(2.7-v[end-1])*(t[end]-t[end-1])/(v[end]-v[end-1])
            grid=np.arange(int(np.floor(stop))+1,dtype=np.float64)
            # Causal sample-and-hold: a prefix cannot use a later sensor reading.
            k=np.searchsorted(t,grid,side='right')-1
            x=np.c_[v[k],i[k],temp[k],grid].astype(np.float32)
            q=np.r_[0.,np.cumsum(-.5*(i[:-1]+i[1:])*np.diff(t)/3600.)]
            # Offline reference uses native-time current and reported full-cycle
            # capacity. Neither capacity nor future samples enter model inputs.
            yy=100*(1-np.interp(grid,t,q)/cap)
            records.append(dict(x=x,y=np.clip(yy,0,100).astype(np.float32),record=idx,capacity=cap*1000))
            audit.append(dict(cell=cell,record=idx,seconds=len(grid)-1,capacity_Ah=cap,charge_to_cutoff_Ah=float(np.interp(stop,t,q)),capacity_relative_difference=float(np.interp(stop,t,q)/cap-1),clipped_fraction=float(np.mean((yy<0)|(yy>100))),source_samples=len(t),max_native_gap_s=float(np.diff(t[:end+1]).max())))
        assert records
        initial=records[0]['capacity'];offsets=np.r_[0,np.cumsum([len(r['y']) for r in records])]
        np.savez_compressed(OUT/'data'/f'{cell}_fixed1.npz',x=np.concatenate([r['x'] for r in records]),y=np.concatenate([r['y'] for r in records]),offsets=offsets,record=[r['record'] for r in records],capacity=[r['capacity'] for r in records],soh=[100*r['capacity']/initial for r in records])
        maximum=max(maximum,max(len(r['y']) for r in records))
    original=json.loads((PKG/'protocol/experiment_manifest.json').read_text());jobs=[]
    for fold,test in enumerate(CELLS):
        val=CELLS[(fold+1)%len(CELLS)];train=[c for c in CELLS if c not in (test,val)]
        for old in original['jobs']:
            if old['phase']!='primary' or old.get('ablation'):continue
            j=copy.deepcopy(old);j.update(phase='cv',fold=fold,train=train,validation=[val],test=[test],protocol='v71_nasa_external')
            j['params']['batch']=16
            j['id']=f"nasa_f{fold}_{j['family']}_s{j['seed']}";jobs.append(j)
    manifest=dict(seeds=original['seeds'],primary_cells=CELLS,jobs=jobs,max_steps=((maximum+31)//32)*32,training_clock='1 Hz causal sample-and-hold from native NASA readings',scope='Four held-cell-out folds; two training cells, one validation cell, one test cell per fold; no new HPO',normalization='V 2.5..4.3, T 0..60, t 0..7200; current range fitted on training cells')
    protocol=dict(source_page='https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/',source_zip='https://phm-datasets.s3.amazonaws.com/NASA/5.+Battery+Data+Set.zip',source_sha256='82302a7db4fc1b34e0b6676326610438d43b816bdf11a69d1d012a464ef2f92e',citation='B. Saha and K. Goebel (2007). Battery Data Set, NASA Ames Prognostics Data Repository.',selected_cells=CELLS,selection_reason='Standard first battery-aging group; fixed before evaluating any predictions; all four cells retained',source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(SRC.glob('*'))},sample_interval_s=1,input_resampling='causal zero-order hold of native measurements; not claimed to be native 1 Hz acquisition',soc_reference='100*(1-native trapezoidal discharged Ah/reported Capacity); full-charge initial state; evaluate only through common 2.7V cutoff; clipped to [0,100]',soh_reference='reported Capacity / first eligible discharge capacity of that cell *100',capacity_role='offline labels only; not supplied to model; no test capacity in Coulomb baseline',external_status='New cohort introduced after main recipe freeze; cross-cohort replication with training on separate NASA cells, not zero-shot transfer or a large-population claim',training_jobs=len(jobs),max_steps=manifest['max_steps'],records=len(audit),excluded=excluded)
    for name,obj in [('experiment_manifest.json',manifest),('protocol.json',protocol),('reference_audit.json',audit)]: (OUT/name).write_text(json.dumps(obj,indent=2),encoding='utf-8')
    for p in SRC.glob('*readme*'):(OUT/p.name).write_bytes(p.read_bytes())
    print(json.dumps(dict(records=len(audit),excluded=len(excluded),max_steps=manifest['max_steps'],jobs=len(jobs),max_capacity_relative_disagreement=max(abs(r['capacity_relative_difference']) for r in audit)),indent=2))

if __name__=='__main__':main()
