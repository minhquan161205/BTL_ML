"""Strict, one-hour RF/Chronos application adapter and exact error identities.

No fitting or tuning in the inference API. History ends before forecast time.
The recipe is the already frozen 50/50 combination, not a new architecture.
"""
from pathlib import Path
import sys,json,hashlib,time
import numpy as np
import pandas as pd
import joblib

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'outputs/modern_model_deps')]
TZ='America/New_York'
FEATURES=['zone_id','hour','day_of_week','is_weekend','lag_1','lag_2','lag_24','lag_168','rolling_mean_24']
CONTEXT=672

def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,obj):Path(p).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def rf_path(service):
 paths=list((ROOT/'Mo_hinh/04_Random_Forest/rf_v2/Ket_qua'/service.capitalize()).glob('*/pipeline.joblib'))
 if len(paths)!=1:raise ValueError('Ambiguous RF checkpoint')
 return paths[0]
def load_rf(service):return joblib.load(rf_path(service))

def average(r,c,chronos_weight=.5):
 r=np.asarray(r,dtype=float);c=np.asarray(c,dtype=float)
 if r.ndim!=1 or r.shape!=c.shape or not len(r):raise ValueError('Expected aligned nonempty vectors')
 if not np.isfinite(r).all() or not np.isfinite(c).all() or (r<0).any() or (c<0).any():raise ValueError('Invalid component forecasts')
 if not np.isfinite(chronos_weight) or not 0<=chronos_weight<=1:raise ValueError('Invalid convex weight')
 return (1-chronos_weight)*r+chronos_weight*c

def identities(y,r,c):
 y,r,c=[np.asarray(x,dtype=float) for x in (y,r,c)]
 if y.shape!=r.shape or y.shape!=c.shape or not np.isfinite(y).all():raise ValueError('Labels not aligned')
 b=average(r,c);er=r-y;ec=c-y;eb=b-y
 mr,mc,mb=[float(np.mean(e**2)) for e in (er,ec,eb)]
 ar,ac,ab=[float(np.mean(np.abs(e))) for e in (er,ec,eb)]
 product=float(np.mean(er*ec));disagreement=float(np.mean((r-c)**2))
 cancellation=float(np.mean(np.where(er*ec<0,np.minimum(np.abs(er),np.abs(ec)),0)))
 np.testing.assert_allclose(mb,(mr+mc+2*product)/4,rtol=1e-12,atol=1e-12)
 np.testing.assert_allclose(mb,(mr+mc)/2-disagreement/4,rtol=1e-12,atol=1e-12)
 np.testing.assert_allclose(ab,(ar+ac)/2-cancellation,rtol=1e-12,atol=1e-12)
 return dict(RF_MSE=mr,Chronos_MSE=mc,ensemble_MSE=mb,RF_MAE=ar,Chronos_MAE=ac,ensemble_MAE=ab,
  mean_error_product=product,disagreement_MSE=disagreement,MAE_cancellation=cancellation,
  opposite_error_fraction=float((er*ec<0).mean()),error_correlation=float(np.corrcoef(er,ec)[0,1]),
  RF_bias=float(er.mean()),Chronos_bias=float(ec.mean()),ensemble_bias=float(eb.mean()),
  mse_better_than_RF=bool(mb<mr),mae_better_than_both=bool(ab<min(ar,ac)))

def load_chronos():
 import torch
 from chronos import Chronos3Pipeline
 folder=ROOT/'outputs/pretrained/chronos-3-mini'
 provenance=read(ROOT/'Mo_hinh/07_Strong_Models/download_manifest.json')
 for name,digest in provenance['chronos_files'].items():
  if not (folder/name).exists():raise FileNotFoundError(f'Missing pretrained file {folder/name}; see download_manifest.json')
  if sha(folder/name)!=digest:raise ValueError('Pretrained checkpoint differs from frozen recipe')
 torch.set_num_threads(4)
 return Chronos3Pipeline.from_pretrained(str(folder),device_map='cpu')

def chronos_batch(pipe,contexts):
 import torch
 if not contexts or any(np.asarray(v).shape!=(10,CONTEXT) for v in contexts):raise ValueError('Expected ten-zone 672-hour contexts')
 if any(not np.isfinite(v).all() or (np.asarray(v)<0).any() for v in contexts):raise ValueError('Invalid contexts')
 with torch.inference_mode():
  quantiles,_=pipe.predict_quantiles(contexts,prediction_length=1,quantile_levels=[.1,.5,.9],
   batch_size=len(contexts)*10,context_length=CONTEXT,cross_learning=False,
   snap_integers=False,clip_nonnegative=True,context_upsampling=False,symmetric_averaging=True)
 out=np.concatenate([v.detach().cpu().float().numpy()[:,0,1] for v in quantiles])
 if len(out)!=len(contexts)*10 or not np.isfinite(out).all():raise ValueError('Bad Chronos output')
 return np.maximum(out.astype(float),0).reshape(-1,10)

def raw_panel(service):
 frame=pd.read_parquet(ROOT/'Chuan_bi_chung/03_Chon_khu_vuc/Ket_qua'/f'{service}_selected_hourly.parquet')
 frame=frame[['target_hour','zone_id','pickup_count']].sort_values(['target_hour','zone_id']).reset_index(drop=True)
 wide=frame.pivot(index='target_hour',columns='zone_id',values='pickup_count').sort_index(axis=1)
 if wide.isna().any().any():raise ValueError('Incomplete historical panel')
 return frame,wide.index,wide.columns.to_numpy(dtype=int),wide.to_numpy(dtype=float)

def validate_history(frame,origin,zones,anchor):
 origin=pd.Timestamp(origin)
 if origin.tzinfo is None or origin!=origin.floor('h'):raise ValueError('Forecast time must be timezone-aware and on the hour')
 origin=origin.tz_convert(TZ)
 required=['target_hour','zone_id','pickup_count']
 if not set(required).issubset(frame):raise ValueError('Missing historical columns')
 f=frame[required].copy()
 if not isinstance(f.target_hour.dtype,pd.DatetimeTZDtype):raise ValueError('History must have timezone-aware timestamps')
 f.target_hour=f.target_hour.dt.tz_convert(TZ)
 if f[required].isna().any().any() or f.duplicated(['target_hour','zone_id']).any():raise ValueError('Missing or duplicate rows')
 if (f.target_hour>=origin).any():raise ValueError('Current/future actual counts are forbidden')
 if set(f.zone_id.unique())!=set(zones):raise ValueError('Zone set differs from model')
 y=f.pickup_count.to_numpy(dtype=float)
 if not np.isfinite(y).all() or (y<0).any() or not np.equal(y,np.floor(y)).all():raise ValueError('Counts must be finite nonnegative integers')
 wide=f.pivot(index='target_hour',columns='zone_id',values='pickup_count').reindex(columns=zones)
 expected=pd.date_range(anchor,origin,inclusive='left',freq='h')
 if len(expected)<CONTEXT or not wide.index.equals(expected) or wide.isna().any().any():raise ValueError('History is too short, discontinuous, or not at required anchor')
 return wide.to_numpy(dtype=float),wide.index,origin

def features_from_history(values,hours,zones,start,origin):
 """Build the nine shared F1 columns, without constructing a target label."""
 if start>origin:raise ValueError('Forecast must follow RF training cutoff')
 after=pd.date_range(start,origin,freq='h')
 ids=np.arange(len(hours)-len(after)+1,len(hours)+1)
 if len(ids)!=len(after) or ids.min()<168:raise ValueError('Insufficient RF warm-up history')
 # Each index identifies the forecast hour; lag1 at the last index is y[-1].
 sums=np.vstack([np.zeros((1,10)),np.cumsum(values,axis=0)])
 data=dict(zone_id=np.tile(zones,len(ids)),hour=np.repeat(after.hour,10),
   day_of_week=np.repeat(after.dayofweek,10),is_weekend=np.repeat((after.dayofweek>=5).astype(int),10))
 for lag in [1,2,24,168]:data[f'lag_{lag}']=values[ids-lag].ravel()
 data['rolling_mean_24']=((sums[ids]-sums[ids-24])/24).ravel()
 return pd.DataFrame(data)[FEATURES]

class RFChronosForecaster:
 """Prototype inference service: full observed panel -> next-hour ten zones.

 History begins at 2023-01-01 for this fitted project snapshot. RF requires
 a contiguous post-training prefix; do not pass only the most recent hour.
 """
 def __init__(self,service,chronos=None):
  if service not in ['yellow','green']:raise ValueError('Unknown service')
  self.service=service;self.rf=load_rf(service);self.pipe=chronos if chronos is not None else load_chronos()
  self.zones=np.asarray(self.rf.named_steps['preprocess'].named_transformers_['categorical'].categories_[0],dtype=int)
  self.anchor=pd.Timestamp('2023-01-01',tz=TZ)
  self.start=pd.Timestamp('2023-05-01',tz=TZ)
 def forecast(self,history,origin):
  total=time.perf_counter();values,hours,origin=validate_history(history,origin,self.zones,self.anchor)
  if origin<self.start:raise ValueError('Forecast precedes fitted RF cutoff')
  before=time.perf_counter();X=features_from_history(values,hours,self.zones,self.start,origin)
  feature_seconds=time.perf_counter()-before
  before=time.perf_counter();r=self.rf.predict(X)[-10:];rf_seconds=time.perf_counter()-before
  before=time.perf_counter();c=chronos_batch(self.pipe,[values[-CONTEXT:].T.astype('float32')])[0]
  chronos_seconds=time.perf_counter()-before
  point=average(r,c)
  result=pd.DataFrame(dict(service=self.service,target_hour=origin,zone_id=self.zones,RF=r,Chronos=c,y_pred=point))
  timing=dict(total_seconds=time.perf_counter()-total,feature_seconds=feature_seconds,RF_seconds=rf_seconds,
   Chronos_seconds=chronos_seconds,chronos_weight=.5,context_hours=CONTEXT,
   last_observation=str(hours[-1]),forecast_origin=str(origin),horizon_hours=1)
  return result,timing
