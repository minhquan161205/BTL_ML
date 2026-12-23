"""End-to-end observed-history replay, fresh inference, causality and reload tests."""
from pathlib import Path
import sys,time,json
import numpy as np
import pandas as pd
import psutil
from ensemble import *
from predict import verify_recipe
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
OUT=HERE/'Ket_qua_20261222'
ORIGINAL=ROOT/'Mo_hinh/07_Strong_Models/Ket_qua_blend_20261222'
CHRONOS=ROOT/'Mo_hinh/05_Chronos_3_Mini/Ket_qua_thuc_20261222'

def references(service,parts=('validation','test')):
 frames=[]
 for part in parts:
  rdir=ROOT/'Mo_hinh/04_Random_Forest/rf_v2/Ket_qua'
  rfile=list((rdir/service.capitalize()).glob('*/validation_predictions.parquet'))[0] if part=='validation' else rdir/'Test_thang_6'/f'{service}_test.parquet'
  r=pd.read_parquet(rfile).sort_values(['target_hour','zone_id']).reset_index(drop=True)
  cfile=CHRONOS/(f'{service}_validation_672_joint_zones.parquet' if part=='validation' else f'{service}_test.parquet')
  c=pd.read_parquet(cfile).sort_values(['target_hour','zone_id']).reset_index(drop=True)
  b=pd.read_parquet(ORIGINAL/'predictions'/f'{service}_{part}.parquet').sort_values(['target_hour','zone_id']).reset_index(drop=True)
  for f in [c,b]:
   pd.testing.assert_frame_equal(r[['target_hour','zone_id']],f[['target_hour','zone_id']],check_dtype=False)
   np.testing.assert_array_equal(r.y_true,f.y_true)
  np.testing.assert_array_equal(b.y_pred,average(r.y_pred,c.y_pred))
  out=r[['target_hour','zone_id','y_true']].copy();out['RF']=r.y_pred;out['Chronos']=c.y_pred;out['ensemble']=b.y_pred
  frames.append(out)
 return pd.concat(frames,ignore_index=True)

def main():
 verify_recipe();folder=OUT/'replay';folder.mkdir(exist_ok=False);examples=HERE/'examples';examples.mkdir(exist_ok=True)
 rng=np.random.default_rng(20261222)
 may=pd.date_range('2023-05-01',periods=24,freq='h',tz=TZ)
 june=pd.date_range('2023-06-01','2023-07-01',inclusive='left',freq='h',tz=TZ)
 origins=may.append(june[np.sort(rng.choice(len(june),12,replace=False))])
 rss=lambda:psutil.Process().memory_info().rss/1024**2
 before_rss=rss();t=time.perf_counter();pipe=load_chronos();load_seconds=time.perf_counter()-t
 timings=[];results=[];checks=[]
 for service in ['yellow','green']:
  engine=RFChronosForecaster(service,pipe);raw,hours,zones,values=raw_panel(service)
  ref=references(service)
  snapshot=raw[raw.target_hour<may[0]].copy()
  snapshot.to_parquet(examples/f'{service}_observed_until_2023_04_30.parquet',index=False)
  first=None
  for i,origin in enumerate(origins):
   observed=raw[raw.target_hour<origin].copy()
   pred,timing=engine.forecast(observed,origin)
   saved=ref[ref.target_hour==origin].sort_values('zone_id').reset_index(drop=True)
   for field in ['RF','Chronos']:
    np.testing.assert_allclose(pred[field],saved[field],rtol=1e-5 if field=='Chronos' else 1e-10,atol=1e-4 if field=='Chronos' else 1e-8)
   np.testing.assert_allclose(pred.y_pred,saved.ensemble,rtol=1e-5,atol=1e-4)
   np.testing.assert_array_equal(pred.y_pred,average(pred.RF,pred.Chronos))
   pred['y_true']=saved.y_true.to_numpy();results.append(pred)
   timings.append(dict(service=service,index=i,**timing,RSS_MiB=rss(),
    max_abs_difference_saved=float(np.max(np.abs(pred.y_pred.to_numpy()-saved.ensemble.to_numpy())))))
   if first is None:first=pred.copy()
   if i%12==0:print('REPLAY',service,i+1,'/',len(origins),'seconds',round(timing['total_seconds'],3),flush=True)
  # Identical requests cannot depend on preceding forecasts.
  again,_=engine.forecast(snapshot,may[0]);np.testing.assert_array_equal(again.y_pred,first.y_pred)
  checks.append(dict(service=service,test='repeatability',status='passed'))
  # A direct call receiving the current/future true count fails before inference.
  try:engine.forecast(raw,may[0])
  except ValueError:checks.append(dict(service=service,test='future_input_rejected',status='passed'))
  else:raise AssertionError('Future observations were accepted')
  # Earlier RF batch results invariant to large perturbations of later observations.
  boundary=pd.Timestamp('2023-06-01',tz=TZ);v,h,_=validate_history(raw[raw.target_hour<boundary],boundary,zones,engine.anchor)
  altered=v.copy();altered[h>=pd.Timestamp('2023-05-02',tz=TZ)]=altered[h>=pd.Timestamp('2023-05-02',tz=TZ)]*4+100
  X=features_from_history(altered,h,zones,engine.start,boundary)
  np.testing.assert_allclose(engine.rf.predict(X)[:10],first.RF,rtol=1e-10,atol=1e-8)
  checks.append(dict(service=service,test='RF_future_prefix_invariance',status='passed'))
  a=hours.get_indexer(pd.DatetimeIndex([may[0],may[12]]))
  contexts=[values[t-672:t].T.astype('float32') for t in a]
  baseline=chronos_batch(pipe,contexts)[0]
  perturbed=[contexts[0],np.full_like(contexts[1],10000.)]
  np.testing.assert_allclose(chronos_batch(pipe,perturbed)[0],baseline,rtol=1e-6,atol=1e-5)
  checks.append(dict(service=service,test='Chronos_cross_origin_isolation',status='passed'))
  # A newly loaded RF object has no hidden online state.
  restored=RFChronosForecaster(service,pipe);p,_=restored.forecast(snapshot,may[0])
  np.testing.assert_array_equal(p.y_pred,first.y_pred)
  checks.append(dict(service=service,test='RF_cold_reload',status='passed'))
 steady_rss=rss()
 # Reload pretrained tensors as well and repeat a complete request.
 fresh=load_chronos();engine=RFChronosForecaster('yellow',fresh)
 raw,_,_,_=raw_panel('yellow');p,_=engine.forecast(raw[raw.target_hour<may[0]],may[0])
 r=references('yellow');saved=r[r.target_hour==may[0]].sort_values('zone_id')
 np.testing.assert_allclose(p.y_pred,saved.ensemble,rtol=1e-5,atol=1e-4)
 checks.append(dict(service='yellow',test='full_pretrained_checkpoint_reload',status='passed'))
 pd.concat(results,ignore_index=True).to_parquet(folder/'fresh_predictions.parquet',index=False)
 pd.DataFrame(timings).to_csv(folder/'timings.csv',index=False)
 write(folder/'checks.json',dict(status='passed',fresh_forecast_requests=72,forecast_rows=720,
  exact_average=True,checks=checks,Chronos_load_seconds=load_seconds,RSS_before_MiB=before_rss,
  steady_RSS_MiB=steady_rss,model_reload_extra_memory_excluded=True,
  timing_scope='Warm in-process history validation + feature creation + RF/Chronos inference + combination; excludes file I/O and cold model loading; no GPU.'))
 print('REPLAY PASSED:72 requests,720 predictions; causal inputs, reload and reproducibility.',flush=True)

if __name__=='__main__':
 with threadpool_limits(limits=4):main()
