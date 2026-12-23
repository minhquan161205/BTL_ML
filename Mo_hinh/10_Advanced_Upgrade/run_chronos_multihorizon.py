"""Zero-shot six-step foundation forecast and fixed direct-RF fusion."""
from common import *
import time,joblib,torch
sys.path.insert(0,str(ROOT/'Mo_hinh/09_RF_Chronos_Validation'))
from ensemble import load_chronos
from run_multihorizon import predict,evaluate,save_predictions,DEST

def forecast(pipe,p,t,cache):
 blocks=[]
 for start in range(0,len(t),16):
  file=cache/f'{start:04d}.npz'
  if file.exists():result=np.load(file)['q']
  else:
   contexts=[p.y[i-672:i].T.copy() for i in t[start:start+16]]
   with torch.inference_mode():
    q,_=pipe.predict_quantiles(contexts,prediction_length=6,quantile_levels=[.1,.5,.9],batch_size=len(contexts)*10,context_length=672,cross_learning=False,snap_integers=False,clip_nonnegative=True,context_upsampling=False,symmetric_averaging=True)
   result=np.stack([v.detach().cpu().float().numpy() for v in q]);np.savez_compressed(file,q=result)
  assert result.shape==(min(16,len(t)-start),10,6,3) and np.isfinite(result).all()
  blocks.append(result)
  if start%160==0:print('CHRONOS6',p.service,cache.name,start,len(t),flush=True)
 return np.concatenate(blocks)

def main():
 amendment=OUT/'chronos_six_step_protocol.json'
 if not amendment.exists():write(amendment,dict(created_utc=datetime.now(timezone.utc).isoformat(),models=['Chronos_direct6','RF_Chronos50_direct6'],context=672,weights=[.5,.5],selection='Joint May normalized MAE on horizons1/3/6 including six original declared families; no June tuning',note='Direct six-step RF is the new MIMO RF_F1, not the original RF V2 one-hour model; frozen one-hour 50/50 remains unchanged.'))
 pipe=load_chronos();metrics=[]
 panels={s:Panel(s).graph(Panel(s).train_end) for s in ['yellow','green']}
 for part in ['validation','test']:
  for service,p in panels.items():
   t=p.origins(part,6);cache=DEST/'chronos_cache'/f'{service}_{part}';cache.mkdir(parents=True,exist_ok=True)
   before=time.perf_counter();q=forecast(pipe,p,t,cache);base=predict(joblib.load(DEST/'models'/f'{service}_RF_F1_seed42.joblib'),p,t)[0]
   for name,pred,lo,hi in [('Chronos_direct6',q[:,:,:,1],q[:,:,:,0],q[:,:,:,2]),('RF_Chronos50_direct6',(base+q[:,:,:,1])/2,None,None)]:
    save_predictions(name,p,t,pred,lo,hi,part,42);rows=evaluate(name,p,t,pred,part,42)
    for row in rows:
     row['observed_execution_seconds']=time.perf_counter()-before
     row['timing_scope']='Cache reads and any missing-chunk inference plus direct RF; blind cache generation can precede this phase. Not a fresh-inference latency benchmark.'
    metrics.extend(rows)
   pd.DataFrame(metrics).to_csv(DEST/'foundation_metrics.csv',index=False)
  if part=='validation':
   if not (DEST/'status.json').exists():
    # Compute blind forecasts while graph fits finish; no June labels/metrics enter selection.
    note=json.loads(amendment.read_text(encoding='utf8'));note['June_forecast_cache_may_precede_selection_without_scoring']=True;write(amendment,note)
    for service,p in panels.items():
     cache=DEST/'chronos_cache'/f'{service}_test';cache.mkdir(parents=True,exist_ok=True)
     forecast(pipe,p,p.origins('test',6),cache)
   while not (DEST/'status.json').exists():
    print('Waiting for all six predeclared families before joint May selection',flush=True);time.sleep(20)
   original=pd.read_csv(DEST/'validation_metrics.csv')
   combined=pd.concat([original,pd.DataFrame(metrics)],ignore_index=True);rank=combined.groupby('candidate').normalized_MAE.mean().sort_values()
   write(DEST/'overall_selection.json',dict(selected=rank.index[0],ranking=rank.to_dict(),primary_seed=42,June_used=False,criterion='Joint May services and horizons1/3/6; neural score averages predeclared seeds'))
   print('OVERALL MULTI LOCKED',rank.index[0],flush=True)
 write(DEST/'foundation_status.json',dict(status='completed'));print('CHRONOS6 COMPLETE',flush=True)

if __name__=='__main__':limits();main()
