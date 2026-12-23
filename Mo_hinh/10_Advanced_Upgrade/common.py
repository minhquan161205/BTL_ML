"""Strict January–June experiment panels and causal features; no main-model edits."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib,json,sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OUT=HERE/'Ket_qua_20261223'
sys.path[:0]=[str(ROOT),str(ROOT/'outputs/modern_model_deps'),str(ROOT/'Mo_hinh/07_Strong_Models')]

def write(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def score(y,p):
 e=np.asarray(p,dtype=float)-np.asarray(y,dtype=float)
 if not np.isfinite(e).all():raise ValueError('Nonfinite predictions')
 return dict(MAE=float(np.abs(e).mean()),RMSE=float(np.sqrt((e*e).mean())),bias=float(e.mean()),n=len(e))
def limits():
 import torch
 torch.set_num_threads(4)
 try:torch.set_num_interop_threads(1)
 except RuntimeError:pass

class Panel:
 def __init__(self,service):
  self.service=service
  raw=pd.read_parquet(ROOT/f'Chuan_bi_chung/02_Lam_sach_du_lieu/Ket_qua/{service}_hourly.parquet')
  # A missing count is not an observed zero. Reject damaged panels before modeling.
  wide=raw.pivot(index='target_hour',columns='zone_id',values='pickup_count').sort_index()
  expected=pd.date_range('2023-01-01','2023-07-01',inclusive='left',freq='h',tz='America/New_York')
  if not wide.index.equals(expected) or list(wide.columns)!=list(range(1,264)) or wide.isna().any().any():
   raise ValueError('Incomplete January–June hourly panel; missing observations cannot be filled with zero')
  self.hours=pd.DatetimeIndex(wide.index);self.all_zones=wide.columns.to_numpy(int);self.all=wide.to_numpy(dtype=np.float32)
  selected=pd.read_csv(ROOT/f'Chuan_bi_chung/03_Chon_khu_vuc/Ket_qua/{service}_selected_zones.csv').zone_id
  self.zones=np.sort(selected.to_numpy(int));self.target_indices=np.array([np.where(self.all_zones==z)[0][0] for z in self.zones]);self.y=self.all[:,self.target_indices]
  assert len(self.hours)==4343 and self.y.shape==(4343,10) and np.isfinite(self.all).all() and (self.all>=0).all()
  self.train_end=int(np.flatnonzero(self.hours.month==5)[0]);self.may_end=int(np.flatnonzero(self.hours.month==6)[0])
 def origins(self,part,horizon=1):
  lower,upper={'train':(168,self.train_end),'validation':(self.train_end,self.may_end),'test':(self.may_end,len(self.y))}[part]
  return np.arange(lower,upper-horizon+1)
 def graph(self,end):
  data=np.log1p(self.all[:end]);std=data.std(0);centered=(data-data.mean(0))/np.maximum(std,1e-6)
  corr=centered[:,self.target_indices].T@centered/max(1,end)
  self.neighbors=[]
  for z,j in enumerate(self.target_indices):
   row=corr[z].copy();row[j]=-np.inf;row[std<1e-4]=-np.inf
   self.neighbors.append(np.argsort(row)[-5:][::-1])
  g=np.maximum(corr[:,self.target_indices],0);np.fill_diagonal(g,0)
  for i in range(10):
   keep=np.argsort(g[i])[-3:];mask=np.zeros(10);mask[keep]=1;g[i]*=mask
  g+=np.eye(10);self.adjacency=(g/g.sum(1,keepdims=True)).astype('float32')
  self.scale=np.maximum(self.y[:end].mean(0),1).astype('float32')
  return self
 def features(self,origins,spatial=False,horizon=6,f1=False):
  t=np.asarray(origins);n=len(t);z=10
  # All forecast-time features are functions of timestamps or indices strictly < t.
  past=self.y
  blocks=[np.broadcast_to(np.eye(10,dtype=np.float32),(n,10,10))]
  hour=self.hours[t].hour.to_numpy();dow=self.hours[t].dayofweek.to_numpy()
  calendar=np.column_stack([np.sin(hour*2*np.pi/24),np.cos(hour*2*np.pi/24),np.sin(dow*2*np.pi/7),np.cos(dow*2*np.pi/7),(dow>=5).astype(float)])
  blocks.append(np.broadcast_to(calendar[:,None,:],(n,z,5)))
  lags=[1,2,24,168] if f1 else [1,2,3,6,12,24,48,168]
  for lag in lags:blocks.append(np.sqrt(past[t-lag]+.25)[...,None])
  for width in ([24] if f1 else [6,24,168]):
   chunks=past[t[:,None]-np.arange(1,width+1)[None,:]]
   blocks.append(np.sqrt(chunks.mean(1)+.25)[...,None])
   if not f1:blocks.append(np.sqrt(chunks.std(1)+.25)[...,None])
  baseline=np.stack([past[t+h-168] for h in range(horizon)],axis=-1)
  if not f1:
   blocks.append(np.sqrt(baseline+.25));blocks.append(np.sqrt(np.stack([past[t+h-24] for h in range(horizon)],axis=-1)+.25))
  if spatial:
   for lag in [1,2,24,168]:
    neighbor=np.stack([self.all[t-lag][:,ix] for ix in self.neighbors],axis=1)
    blocks.append(np.sqrt(neighbor+.25));blocks.append(np.sqrt(neighbor.mean(-1)+.25)[...,None])
   total=self.all[t-1].sum(1);blocks.append(np.broadcast_to(np.log1p(total)[:,None,None],(n,10,1)))
  return np.concatenate(blocks,-1).reshape(n*10,-1).astype('float32'),baseline.astype('float32')
 def labels(self,t,horizon=6):return np.stack([self.y[t+h] for h in range(horizon)],axis=-1)
 def keys(self,t):return pd.DataFrame({'target_hour':self.hours[t].repeat(10),'zone_id':np.tile(self.zones,len(t))})

def old_predictions(service,part):
 folder=ROOT/'Mo_hinh/07_Strong_Models/Ket_qua_blend_20261222/predictions'
 return pd.read_parquet(folder/f'{service}_{part}.parquet').sort_values(['target_hour','zone_id']).reset_index(drop=True)

def protect():
 paths=[]
 for name in ['01_Linear_Regression','02_Ridge_Regression','03_Decision_Tree','04_Random_Forest']:
  paths.extend(p for p in (ROOT/'Mo_hinh'/name).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
 paths.extend(p for p in (ROOT/'Mo_hinh/07_Strong_Models/Ket_qua_blend_20261222').rglob('*') if p.is_file())
 return {p.relative_to(ROOT).as_posix():sha(p) for p in paths}

def protocol():
 OUT.mkdir(parents=True,exist_ok=False)
 write(OUT/'protocol.json',dict(status='predeclared',started_utc=datetime.now(timezone.utc).isoformat(),
  scope='January–June2023; Yellow/Green; original ten targets per service; extra zones are auxiliary history only',
  fit='Jan-Apr only; causal meta uses retrospective Feb-Apr base-model OOF',validation='May selection only; frozen joint policy across both services',
  test='June final retrospective comparison; already viewed in prior work, not a pristine holdout',
  multi_horizon=[1,2,3,4,5,6],reported_horizons=[1,3,6],boundary_policy='all six target hours remain in their own train/May/June partition; common origins per horizon comparison',
  configs={'stacking':['ridge_1','ridge_100','cat_residual_3','cat_residual_4','cat_gate_3','cat_spatial_3','cat_tri_3'],
   'multi':['RF_F1','CatBoost_own','CatBoost_spatial','TCN_no_graph','TCN_fixed_graph','TCN_adaptive_graph'],
   'neural_seeds':[42,73],'neural_steps':1200,'neural_cv_steps':400,'quantile_levels':[.1,.5,.9],
   'intervals':{'coverages':[.8,.9],'windows':[168,336]}},
  adoption='Select shared configuration by mean MAE/lag168 across services on May; no June tuning. Point replacement requires May win and June retrospective benefit on both datasets; otherwise keep incumbent. Multi-step extension has independent selection on horizons1/3/6.',
  graph='Train-only positive correlation graph and learned adaptive graph; not a geographic-distance map or official Graph WaveNet reproduction',
  pretraining='Chronos NYC TLC overlap not resolved; all conclusions conditional on historical snapshot',
  protected_sha256=protect(),no_map_implementation=True))

if __name__=='__main__':protocol();print('Protocol fixed; original models protected.')
