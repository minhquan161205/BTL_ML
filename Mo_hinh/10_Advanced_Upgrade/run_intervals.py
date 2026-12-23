"""Prequential, past-only forecast intervals; empirical temporal calibration."""
from common import *
DEST=OUT/'intervals'

def past_radius(errors,coverage,window):
 values=np.asarray(errors,float);result=np.full(len(values),np.nan)
 for i in range(1,len(values)):
  past=values[max(0,i-window):i];k=min(len(past),int(np.ceil((len(past)+1)*coverage)))
  result[i]=np.partition(past,k-1)[k-1]
 return result

def components(service):
 p=Panel(service);blocks=[]
 for fold in [1,2,3]:
  f=pd.read_parquet(ROOT/f'Mo_hinh/09_RF_Chronos_Validation/Ket_qua_20261222/predictions/{service}_fold{fold}.parquet')
  f=f[['target_hour','zone_id','y_true','ensemble']].rename(columns={'ensemble':'y_pred'});f['split']='oof';blocks.append(f)
 for part in ['validation','test']:
  f=old_predictions(service,part)[['target_hour','zone_id','y_true','y_pred']].copy();f['split']=part;blocks.append(f)
 frame=pd.concat(blocks,ignore_index=True).sort_values(['target_hour','zone_id']).reset_index(drop=True)
 times=p.hours.get_indexer(pd.DatetimeIndex(frame.target_hour.unique()).sort_values())
 scale=np.maximum(p.y[times[:,None]-np.arange(1,169)[None,:]].mean(1),1).ravel();frame['scale']=scale
 frame['error']=np.abs(frame.y_true-frame.y_pred)/scale
 return frame

def summarize(f,coverage):
 y=f.y_true.to_numpy();lo=f.lower.to_numpy();hi=f.upper.to_numpy();alpha=1-coverage
 missed=(y<lo)|(y>hi);width=hi-lo
 interval_score=width+2/alpha*np.maximum(lo-y,0)+2/alpha*np.maximum(y-hi,0)
 return dict(n=len(f),nominal=coverage,coverage=float(1-missed.mean()),mean_width=float(width.mean()),interval_score=float(interval_score.mean()),normalized_interval_score=float(np.mean(interval_score/f.scale)))

def main():
 DEST.mkdir(exist_ok=True);(DEST/'predictions').mkdir(exist_ok=True);rows=[];all_frames={}
 for service in ['yellow','green']:
  frame=components(service)
  for window in [168,336]:
   for coverage in [.8,.9]:
    tab=frame.copy();radius=tab.groupby('zone_id').error.transform(lambda v:past_radius(v,coverage,window))*tab.scale
    tab['lower']=np.maximum(0,tab.y_pred-radius);tab['upper']=tab.y_pred+radius
    all_frames[(service,window,coverage)]=tab
    val=tab.loc[tab.split.eq('validation')]
    rows.append(dict(service=service,window=window,split='validation',**summarize(val,coverage)))
 pd.DataFrame(rows).to_csv(DEST/'validation_metrics.csv',index=False)
 # A single policy for both services and nominal coverages; interval score is proper.
 ranking=pd.DataFrame(rows).groupby('window').normalized_interval_score.mean().sort_values();window=int(ranking.index[0])
 write(DEST/'selection.json',dict(window_hours=window,coverages=[.8,.9],criterion='May mean proper interval score, normalized by prior168h mean, across services and coverages',June_used=False,method='Finite-rank normalized absolute residual, per zone, strictly preceding origins; first warm-up uses OOF Feb-Apr',guarantee='Empirical coverage only: temporal dependence and pretrained overlap preclude claiming iid finite-sample coverage guarantee.'))
 for (service,w,coverage),tab in all_frames.items():
  if w!=window:continue
  for part in ['validation','test']:
   f=tab.loc[tab.split.eq(part)].copy()
   f[['target_hour','zone_id','y_true','y_pred','lower','upper','scale']].to_parquet(DEST/'predictions'/f'{service}_{part}_{int(coverage*100)}.parquet',index=False)
   if part=='test':rows.append(dict(service=service,window=w,split=part,**summarize(f,coverage)))
 pd.DataFrame(rows).to_csv(DEST/'metrics.csv',index=False);write(DEST/'status.json',dict(status='completed',window=window))
 print('INTERVALS COMPLETE',pd.DataFrame(rows).loc[lambda x:x.split.eq('test')].to_dict('records'),flush=True)

if __name__=='__main__':main()
