"""Replay selected inference and validate every saved forecast against source labels."""
from common import *
import time,subprocess,joblib
from forecaster import MultiHorizonForecaster,TaxiForecastSystem

def main():
 checks=[];multi=OUT/'multihorizon';panels={s:Panel(s) for s in ['yellow','green']}
 for file in sorted((multi/'predictions').glob('*.parquet')):
  s=file.name.split('_')[0];p=panels[s];part='validation' if file.stem.endswith('validation') else 'test';t=p.origins(part,6);f=pd.read_parquet(file)
  pd.testing.assert_frame_equal(f[['target_hour','zone_id']],p.keys(t),check_dtype=False)
  for h in range(6):
   np.testing.assert_array_equal(f[f'y_true_h{h+1}'].to_numpy(),p.y[t+h].ravel());pred=f[f'y_pred_h{h+1}'].to_numpy();assert np.isfinite(pred).all() and (pred>=0).all()
   if f'q10_h{h+1}' in f:assert (f[f'q10_h{h+1}']<=pred+1e-5).all() and (pred<=f[f'q90_h{h+1}']+1e-5).all()
  checks.append(dict(file=file.name,keys_labels_finite_nonnegative='PASS',rows=len(f)))
 # Fresh single-origin calls, not cached predictions; labels physically masked by adapter.
 replay=[];pipe=None;selected=json.loads((multi/'overall_selection.json').read_text(encoding='utf8'))['selected']
 for service,p in panels.items():
  model=MultiHorizonForecaster(service,pipe);pipe=model.pipe
  for part in ['validation','test']:
   t=int(p.origins(part,6)[24]);history=p.keys(np.arange(t));history['pickup_count']=p.y[:t].ravel()
   before=time.perf_counter();fresh=model.forecast(history,p.hours[t]);elapsed=time.perf_counter()-before
   stored=pd.read_parquet(multi/f'predictions/{service}_{selected}_seed42_{part}.parquet').loc[lambda f:f.target_hour.eq(p.hours[t])].sort_values('zone_id')
   expected=np.stack([stored[f'y_pred_h{h+1}'].to_numpy() for h in range(6)]).ravel()
   np.testing.assert_allclose(fresh.y_pred,expected,rtol=2e-5,atol=.002)
   replay.append(dict(service=service,part=part,origin=p.hours[t].isoformat(),n=len(fresh),seconds=elapsed,max_absolute_difference=float(np.max(np.abs(fresh.y_pred-expected)))))
   forbidden=history.copy();forbidden.loc[len(forbidden)]=[p.hours[t],int(p.zones[0]),0]
   try:model.forecast(forbidden,p.hours[t])
   except ValueError:pass
   else:raise AssertionError('Current-hour actual was accepted')
 before=json.loads((OUT/'protocol.json').read_text(encoding='utf8'))['protected_sha256'];assert before==protect()
 inputs=json.loads((OUT/'environment_and_inputs.json').read_text(encoding='utf8'))['input_sha256']
 assert all(sha(ROOT/path)==digest for path,digest in inputs.items()),'An experiment input changed'
 integrated=[]
 for service,p in panels.items():
  system=TaxiForecastSystem(service);t=p.may_end+24;history=p.keys(np.arange(t));history['pickup_count']=p.y[:t].ravel()
  fresh=system.forecast(history,p.hours[t]);one=fresh.loc[fresh.horizon.eq(1)]
  saved=old_predictions(service,'test').loc[lambda f:f.target_hour.eq(p.hours[t])].sort_values('zone_id')
  np.testing.assert_allclose(one.y_pred,saved.y_pred,rtol=2e-5,atol=.002)
  assert one.lower90.notna().all() and fresh.loc[fresh.horizon.gt(1),'lower90'].isna().all()
  modified=history.copy();modified.loc[modified.target_hour.eq(p.hours[t-1]),'pickup_count']+=3
  changed=system.forecast(modified,p.hours[t]);assert changed.lower90.isna().all()
  assert np.max(np.abs(changed.y_pred.to_numpy()-fresh.y_pred.to_numpy()))>1e-5
  integrated.append(dict(service=service,rows=len(fresh),h1_frozen_champion=True,h2_h6_selected=True,custom_history_requires_new_calibration=True))
 write(OUT/'final/verification.json',dict(status='PASS',multi_prediction_files=checks,fresh_inference=replay,integrated_policy=integrated,protected_files=len(before),input_digests_checked=len(inputs),future_actual_rejected=True,map_implementation=(ROOT/'web/static/map.js').is_file(),browser_visual_tested=False))
 print('VERIFICATION PASS',len(checks),'forecast files;',len(replay),'fresh60-point forecasts;',len(before),'protected original files',flush=True)

if __name__=='__main__':limits();main()
