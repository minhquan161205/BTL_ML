"""Predeclared retrospective Feb-Apr backtests for the fixed 50/50 recipe."""
from pathlib import Path
import sys,time,json
from datetime import datetime,timezone
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path[:0]=[str(HERE),str(ROOT/'Mo_hinh/07_Strong_Models')]
from ensemble import *
from run_strong_benchmark import load,split,ev
from sklearn.base import clone
from threadpoolctl import threadpool_limits

OUT=HERE/'Ket_qua_20261222'

def run():
 OUT.mkdir(exist_ok=False);(OUT/'predictions').mkdir();(OUT/'models').mkdir()
 protected={p.relative_to(ROOT).as_posix():sha(p) for p in (ROOT/'Mo_hinh/07_Strong_Models/Ket_qua_blend_20261222').rglob('*') if p.is_file()}
 protected.update({rf_path(s).relative_to(ROOT).as_posix():sha(rf_path(s)) for s in ['yellow','green']})
 protocol=dict(status='running',started_utc=datetime.now(timezone.utc).isoformat(),
  fixed_recipe=dict(chronos_weight=.5,context=672,grouping='joint_zones',cross_learning=False,horizon_hours=1),
  months=[2,3,4],training='RF cloned and refit on expanding prefixes from Jan8; no fit using validation labels; Chronos no fine-tune',
  context_history='Observed January1 onward, always strictly earlier than origin. Ten zones per service.',
  model_selection_limitation='Retrospective audit of a recipe informed by May in earlier rounds. These backtests are not independent untouched hyperparameter-selection holdouts.',
  existing_RF_hyperparameters_shared_between_services=False,
  shared_ensemble_parameters=True,common_RF_control='Yellow checkpoint hyperparameters also fit on Green; secondary predeclared diagnostic only',
  original_RF_parameters={s:load_rf(s).named_steps['model'].get_params(deep=False) for s in ['yellow','green']},
  weight_sensitivity=[0,.1,.25,.4,.5,.6,.75,.9,1.],no_weight_change_based_on_June=True,
  bootstrap=dict(repetitions=5000,seed=20261222,block_days=[1,3,7],paired_across_zones=True),
  operational_replay=dict(contiguous_hours=24,May_start='2023-05-01',June_origins=12,seed=20261222),
  protected_sha256=protected,source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in [HERE/'ensemble.py',Path(__file__).resolve()]},
  pretraining_overlap='Chronos source list includes NYC TLC; published cutoff2025-01-15. Exact overlap with project2023 not established.',
  June_reused=True)
 write(OUT/'protocol.json',protocol)
 recipe=dict(version='rf_chronos_50_50_v1',services=['yellow','green'],rf_checkpoints={s:rf_path(s).relative_to(ROOT).as_posix() for s in ['yellow','green']},
  rf_sha256={s:sha(rf_path(s)) for s in ['yellow','green']},chronos_cache='outputs/pretrained/chronos-3-mini',
  pretrained_source='https://huggingface.co/amazon/chronos-3-mini',chronos_weight=.5,context_hours=672,
  rf_training_end='2023-04-30T23:00:00-04:00',history_anchor='2023-01-01T00:00:00-05:00',horizon_hours=1)
 write(HERE/'recipe.json',recipe)
 metrics=[];timings=[]
 try:
  before=time.perf_counter();pipe=load_chronos();timings.append(dict(phase='load_chronos',seconds=time.perf_counter()-before))
  for service in ['yellow','green']:
   print('SERVICE',service,flush=True)
   X,y,k=load(service,'train');raw,hours,zones,values=raw_panel(service)
   for fold,(a,b) in enumerate(split.get_cv_indices(k),1):
    print('FOLD',service,fold,flush=True)
    model=clone(load_rf(service));model.set_params(model__n_jobs=4)
    before=time.perf_counter();model.fit(X.iloc[a],y.iloc[a]);RF=model.predict(X.iloc[b]);rf_time=time.perf_counter()-before
    model_file=OUT/'models'/f'{service}_fold{fold}_RF.joblib';joblib.dump(model,model_file,compress=3)
    month_hours=pd.DatetimeIndex(k.iloc[b].target_hour.unique()).sort_values()
    origins=hours.get_indexer(month_hours)
    if (origins<672).any():raise ValueError('Not enough historical context for fixed28-day window')
    original=values[origins].ravel();np.testing.assert_array_equal(original,y.iloc[b].to_numpy())
    before=time.perf_counter();predictions=[]
    for offset in range(0,len(origins),16):
     chunk=origins[offset:offset+16]
     contexts=[values[t-672:t].T.astype('float32') for t in chunk]
     predictions.append(chronos_batch(pipe,contexts).ravel())
     if offset%192==0:print('CHRONOS',service,fold,offset+len(chunk),'/',len(origins),flush=True)
    C=np.concatenate(predictions);chrono_time=time.perf_counter()-before
    tab=k.iloc[b][['target_hour','zone_id']].reset_index(drop=True).copy()
    tab['y_true']=y.iloc[b].to_numpy();tab['RF']=RF;tab['Chronos']=C;tab['ensemble']=average(RF,C);tab['lag_168']=X.iloc[b].lag_168.to_numpy()
    if service=='green':
     common=clone(load_rf('yellow'));common.set_params(model__n_jobs=4)
     common.fit(X.iloc[a],y.iloc[a]);common_pred=common.predict(X.iloc[b])
     tab['RF_common_parameters']=common_pred;tab['ensemble_common_RF']=average(common_pred,C)
     joblib.dump(common,OUT/'models'/f'{service}_fold{fold}_RF_common.joblib',compress=3)
    else:tab['RF_common_parameters']=RF;tab['ensemble_common_RF']=tab.ensemble
    tab.to_parquet(OUT/'predictions'/f'{service}_fold{fold}.parquet',index=False)
    for name in ['RF','Chronos','ensemble','lag_168','RF_common_parameters','ensemble_common_RF']:
     score=ev.regression_metrics(tab.y_true,tab[name]);metrics.append(dict(service=service,fold=fold,month=int(month_hours[0].month),model=name,**score))
    write(OUT/f'{service}_fold{fold}_identities.json',identities(tab.y_true,tab.RF,tab.Chronos))
    timings.append(dict(service=service,fold=fold,RF_fit_predict_seconds=rf_time,Chronos_inference_seconds=chrono_time))
    pd.DataFrame(metrics).to_csv(OUT/'backtest_metrics.csv',index=False);pd.DataFrame(timings).to_csv(OUT/'timings.csv',index=False)
    print('RESULT',service,fold,'RF',round(ev.count_mae(tab.y_true,RF),6),'C',round(ev.count_mae(tab.y_true,C),6),'50/50',round(ev.count_mae(tab.y_true,tab.ensemble),6),flush=True)
  for name,digest in protected.items():assert sha(ROOT/name)==digest,name
  protocol.update(status='completed',finished_utc=datetime.now(timezone.utc).isoformat(),protected_unchanged=True)
  write(OUT/'protocol.json',protocol)
  print('BACKTEST COMPLETE - no tuning or production changes',flush=True)
 except Exception as e:
  protocol.update(status='failed',error=repr(e));write(OUT/'protocol.json',protocol);raise

if __name__=='__main__':
 with threadpool_limits(limits=4):run()
