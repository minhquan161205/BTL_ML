"""Frozen temporal-model protocol; May selection, June evaluation afterwards."""
from pathlib import Path
import sys,json,hashlib,time
from datetime import datetime,timezone
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path[:0]=[str(HERE),str(ROOT/'Mo_hinh/07_Strong_Models')]
from run_strong_benchmark import load,ev,split
from temporal_models import Panel
from normalization import NormalizedLearner as Learner,CONFIGS
import torch
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

OUT=HERE/'Ket_qua_normalization_20261222'
INC=ROOT/'Mo_hinh/07_Strong_Models/Ket_qua_blend_20261222'
SEEDS=[42,73]

def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def combine(parts,encoder=None):
 X=pd.concat([v[0] for v in parts],ignore_index=True)
 y=pd.concat([v[1] for v in parts],ignore_index=True)
 k=pd.concat([v[2] for v in parts],ignore_index=True)
 return Panel(X,y,k,encoder)
def stats(y,p):return ev.regression_metrics(y,p)

def main():
 OUT.mkdir(parents=True,exist_ok=False);(OUT/'models').mkdir();(OUT/'predictions').mkdir()
 protected={p.relative_to(ROOT).as_posix():sha(p) for p in INC.rglob('*') if p.is_file()}
 protected.update({p.relative_to(ROOT).as_posix():sha(p) for folder in ['01_Linear_Regression','02_Ridge_Regression','03_Decision_Tree','04_Random_Forest'] for p in (ROOT/'Mo_hinh'/folder).rglob('*.py')})
 protocol=dict(status='running',started_utc=datetime.now(timezone.utc).isoformat(),
  configurations=CONFIGS,seeds=SEEDS,primary_seed=42,cv_seed=42,cv_steps=120,full_train_steps=400,actual_steps='base steps times configuration budget_factor; 120/400 or 360/1200',
  architecture_width='TSMixer: BN time*zone; temporal64 bottleneck versus reference-style L-to-L; feature32; fusion48',selection='mean May MAE / May lag168 MAE across both services and both seeds',
  configuration_shared_between_services=True,train_months=[1,2,3,4],selection_month=5,test_month=6,
  early_stopping=False,refit_on_May=False,pretrained=False,
  implementation='Custom compact paper-guided PyTorch implementations. Not official DeepAR/TSMixer/TFT libraries; not full paper benchmark reproductions.',
  causal_improvement='raw versus residual around a deterministic historical weekly profile. Per-(time,zone) BatchNorm; controlled normalization change and separate reference-style temporal core; 400-versus-1200 budget. RF predictions never used.',
  fairness='Controlled direct/residual comparison at fixed context within each architecture; additional context-length ablation. A seasonal prior is an inductive bias, not a newly invented architecture.',
  test_limitation='June repeatedly inspected in earlier rounds; no claim of pristine holdout or universal superiority.',
  protected_sha256=protected,
  source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in [HERE/'temporal_models.py',HERE/'revisions.py',HERE/'normalization.py',Path(__file__).resolve()]},
  sources={'deepar':'https://arxiv.org/abs/1704.04110','tsmixer':'https://arxiv.org/abs/2303.06053','tft':'https://arxiv.org/abs/1912.09363'})
 write(OUT/'manifest.json',protocol)
 train={s:load(s,'train') for s in ['yellow','green']};val={s:load(s,'validation') for s in train}
 cvrows=[];may=[]
 # Data transforms fit on each fold's train prefix only.
 for name,cfg in CONFIGS.items():
  print('CANDIDATE',name,flush=True)
  for service in train:
   X,y,k=train[service]
   for fold,(a,b) in enumerate(split.get_cv_indices(k),1):
    assert np.array_equal(a,np.arange(len(a))) and b[0]==a[-1]+1
    p=Panel(X.iloc[a].reset_index(drop=True),y.iloc[a],k.iloc[a].reset_index(drop=True))
    joint=Panel(X.iloc[np.r_[a,b]].reset_index(drop=True),y.iloc[np.r_[a,b]],k.iloc[np.r_[a,b]].reset_index(drop=True),p.encoder)
    t=time.perf_counter();model=Learner(cfg,42,protocol['cv_steps']).fit(p)
    pred,_,_=model.predict(joint,p.n);score=stats(y.iloc[b],pred)
    cvrows.append(dict(candidate=name,service=service,fold=fold,seconds=time.perf_counter()-t,**score))
    pd.DataFrame(cvrows).to_csv(OUT/'cv_results.csv',index=False)
    print('CV',service,fold,round(score['MAE'],6),round(time.perf_counter()-t,1),'sec',flush=True)
   p=Panel(X,y,k);joint=combine([train[service],val[service]],p.encoder)
   for seed in SEEDS:
    t=time.perf_counter()
    def progress(step,loss):
     if step==1 or step%80==1 or step==protocol['full_train_steps']:print('TRAIN',name,service,seed,step,round(loss,5),flush=True)
    model=Learner(cfg,seed,protocol['full_train_steps']).fit(p,progress)
    fit_seconds=time.perf_counter()-t
    artifact=OUT/'models'/f'{service}_{name}_seed{seed}.pt'
    torch.save(model,artifact)
    restored=torch.load(artifact,weights_only=False,map_location='cpu')
    before=time.perf_counter();pred,lo,hi=restored.predict(joint,p.n);inference_seconds=time.perf_counter()-before
    original=model.predict(joint,p.n,p.n+2)[0]
    np.testing.assert_allclose(original,pred[:20],rtol=1e-5,atol=1e-4)
    tab=ev.make_prediction_table(val[service][2],val[service][1],pred,name,'validation','custom_paper_guided_seed_'+str(seed))
    if cfg['family']!='tsmixer':tab['q10']=lo;tab['q90']=hi
    tab.to_parquet(OUT/'predictions'/f'{service}_{name}_seed{seed}_validation.parquet',index=False)
    score=stats(val[service][1],pred)
    row=dict(candidate=name,service=service,seed=seed,split='validation',family=cfg['family'],
        normalized_MAE=score['MAE']/ev.count_mae(val[service][1],val[service][0].lag_168),
        parameter_count=model.parameter_count,fit_seconds=fit_seconds,inference_seconds=inference_seconds,
        checkpoint_MiB=artifact.stat().st_size/1024**2,**score)
    may.append(row);pd.DataFrame(may).to_csv(OUT/'validation_results.csv',index=False)
    write(OUT/'models'/f'{service}_{name}_seed{seed}_training.json',model.trace)
    print('MAY',name,service,seed,round(score['MAE'],6),round(fit_seconds,1),'sec',flush=True)
 frame=pd.DataFrame(may)
 ranking=frame.groupby('candidate').normalized_MAE.mean().sort_values().reset_index()
 ranking.to_csv(OUT/'ranking_by_May.csv',index=False)
 selected=ranking.iloc[0].candidate
 families={family:ranking[ranking.candidate.isin([n for n,c in CONFIGS.items() if c['family']==family])].iloc[0].candidate for family in sorted({c['family'] for c in CONFIGS.values()})}
 choice=dict(selected=selected,family_winners=families,primary_seed=42,robustness_seed=73,selection_split='May only',selection_aggregates_both_seeds=True)
 write(OUT/'selected_configuration.json',choice) # No June table has been opened above.
 print('LOCKED',choice,flush=True)
 results=[]
 # Score both seeds to show stability; seed42 is the predeclared primary forecast.
 for name in families.values():
  for service in train:
   T=load(service,'test')
   for seed in SEEDS:
    model=torch.load(OUT/'models'/f'{service}_{name}_seed{seed}.pt',weights_only=False,map_location='cpu')
    joint=combine([train[service],val[service],T],model.train.encoder)
    start=model.train.n+len(val[service][0])//10;t=time.perf_counter()
    pred,lo,hi=model.predict(joint,start)
    tab=ev.make_prediction_table(T[2],T[1],pred,name,'test','family_locked_on_May_seed_'+str(seed))
    if CONFIGS[name]['family']!='tsmixer':tab['q10']=lo;tab['q90']=hi
    tab.to_parquet(OUT/'predictions'/f'{service}_{name}_seed{seed}_test.parquet',index=False)
    results.append(dict(service=service,model=name,seed=seed,split='test',inference_seconds=time.perf_counter()-t,**stats(T[1],pred)))
    print('JUNE',name,service,seed,round(results[-1]['MAE'],6),flush=True)
 pd.DataFrame(results).to_csv(OUT/'test_results.csv',index=False)
 for name,digest in protected.items():assert sha(ROOT/name)==digest,name
 protocol.update(status='completed',selection=choice,finished_utc=datetime.now(timezone.utc).isoformat(),protected_unchanged=True)
 write(OUT/'manifest.json',protocol)
 print('DONE: four normalization configurations, 24 CV fits and 16 train refits; old blend preserved.',flush=True)

if __name__=='__main__':
 torch.set_num_threads(4)
 with threadpool_limits(limits=4):main()
