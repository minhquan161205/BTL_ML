"""Direct six-hour and graph-temporal experiments with horizon-safe labels."""
from common import *
import time,joblib,torch
from sklearn.ensemble import RandomForestRegressor
from catboost import CatBoostRegressor
from threadpoolctl import threadpool_limits
from graph_models import GraphLearner

CONFIGS={'RF_F1':dict(kind='rf',spatial=False,f1=True),'CatBoost_own':dict(kind='cat',spatial=False,f1=False),
 'CatBoost_spatial':dict(kind='cat',spatial=True,f1=False),'TCN_no_graph':dict(kind='graph',graph='none'),
 'TCN_fixed_graph':dict(kind='graph',graph='fixed'),'TCN_adaptive_graph':dict(kind='graph',graph='adaptive')}
DEST=OUT/'multihorizon'

def fit(p,t,end,cfg,seed,steps):
 p.graph(end)
 if cfg['kind']=='graph':return GraphLearner(cfg['graph'],seed,steps).fit(p,t,end)
 x,b=p.features(t,cfg['spatial'],6,cfg['f1']);y=p.labels(t).reshape(-1,6)
 if cfg['kind']=='rf':model=RandomForestRegressor(n_estimators=160,max_depth=16,min_samples_leaf=15,max_features=.8,n_jobs=4,random_state=seed);target=y
 else:model=CatBoostRegressor(iterations=600,depth=6,learning_rate=.04,loss_function='MultiRMSE',l2_leaf_reg=15,thread_count=4,random_seed=seed,verbose=False,allow_writing_files=False,has_time=True);target=np.sqrt(y+.25)-np.sqrt(b.reshape(-1,6)+.25)
 model.fit(x,target);return dict(model=model,cfg=cfg)

def predict(model,p,t):
 if isinstance(model,GraphLearner):return model.predict(p,t)
 cfg=model['cfg'];x,b=p.features(t,cfg['spatial'],6,cfg['f1']);raw=model['model'].predict(x).reshape(-1,10,6)
 pred=raw if cfg['kind']=='rf' else np.maximum(np.maximum(raw+np.sqrt(b+.25),0)**2-.25,0)
 return pred,None,None

def evaluate(name,p,t,pred,part,seed):
 y=p.labels(t);_,base=p.features(t,False,6,True);rows=[]
 for h in [1,3,6]:
  i=h-1;s=score(y[:,:,i].ravel(),pred[:,:,i].ravel());baseline=score(y[:,:,i].ravel(),base[:,:,i].ravel())['MAE']
  rows.append(dict(candidate=name,service=p.service,split=part,seed=seed,horizon=h,normalized_MAE=s['MAE']/baseline,baseline_MAE=baseline,**s))
 return rows

def save_predictions(name,p,t,pred,lo,hi,part,seed):
 tab=p.keys(t)
 for h in range(6):
  tab[f'y_true_h{h+1}']=p.y[t+h].ravel();tab[f'y_pred_h{h+1}']=pred[:,:,h].ravel()
  if lo is not None:tab[f'q10_h{h+1}']=lo[:,:,h].ravel();tab[f'q90_h{h+1}']=hi[:,:,h].ravel()
 tab.to_parquet(DEST/'predictions'/f'{p.service}_{name}_seed{seed}_{part}.parquet',index=False)

def run(only=None,collect=False):
 DEST.mkdir(exist_ok=True);(DEST/'models').mkdir(exist_ok=True);(DEST/'predictions').mkdir(exist_ok=True)
 panels={s:Panel(s) for s in ['yellow','green']};rows=[];cv=[]
 previous=pd.concat([pd.read_csv(f) for f in DEST.glob('validation_metrics*.csv')],ignore_index=True) if list(DEST.glob('validation_metrics*.csv')) else pd.DataFrame()
 previous_cv=pd.concat([pd.read_csv(f) for f in DEST.glob('cv*.csv')],ignore_index=True) if list(DEST.glob('cv*.csv')) else pd.DataFrame()
 metric_file=DEST/(f'validation_metrics_{only}.csv' if only else 'validation_metrics.csv')
 cv_file=DEST/(f'cv_{only}.csv' if only else 'cv.csv')
 for name,cfg in ([] if collect else CONFIGS.items()):
  if only and name!=only:continue
  for service,p in panels.items():
   # Expanding Jan-Mar -> April diagnostic, all labels remain before the fold boundary.
   cutoff=int(np.flatnonzero(p.hours.month==4)[0]);a=np.arange(168,cutoff-5);b=np.arange(cutoff,p.train_end-5)
   cached=previous_cv.loc[previous_cv.candidate.eq(name)&previous_cv.service.eq(service)] if len(previous_cv) else pd.DataFrame()
   if len(cached)>=3:cv.extend(cached.drop_duplicates(['candidate','service','horizon']).to_dict('records'))
   else:
    print('MULTI CV',name,service,flush=True)
    model=fit(p,a,cutoff,cfg,42,400);pred,_,_=predict(model,p,b);cv.extend(evaluate(name,p,b,pred,'cv_April',42))
   pd.DataFrame(cv).to_csv(cv_file,index=False)
   for seed in ([42,73] if cfg['kind']=='graph' else [42]):
    cached=previous.loc[previous.candidate.eq(name)&previous.service.eq(service)&previous.seed.eq(seed)] if len(previous) else pd.DataFrame()
    if len(cached)>=3 and (DEST/'models'/f'{service}_{name}_seed{seed}.joblib').exists() and (DEST/'predictions'/f'{service}_{name}_seed{seed}_validation.parquet').exists():
     rows.extend(cached.drop_duplicates(['candidate','service','seed','horizon']).to_dict('records'));pd.DataFrame(rows).to_csv(metric_file,index=False);continue
    print('MULTI TRAIN',name,service,seed,flush=True);t=time.perf_counter()
    model=fit(p,p.origins('train',6),p.train_end,cfg,seed,1200)
    file=DEST/'models'/f'{service}_{name}_seed{seed}.joblib';joblib.dump(model,file,compress=3)
    restored=joblib.load(file)
    pred,lo,hi=predict(restored,p,p.origins('validation',6))
    save_predictions(name,p,p.origins('validation',6),pred,lo,hi,'validation',seed)
    result=evaluate(name,p,p.origins('validation',6),pred,'validation',seed)
    for row in result:row['fit_predict_seconds']=time.perf_counter()-t
    rows.extend(result);pd.DataFrame(rows).to_csv(metric_file,index=False)
    short=predict(restored,p,p.origins('validation',6)[:2])[0];np.testing.assert_allclose(short,pred[:2],rtol=1e-5,atol=1e-4)
    print('MULTI MAY',name,service,seed,[round(x['MAE'],4) for x in result],flush=True)
 if only:
  write(DEST/f'status_{only}.json',dict(status='May complete',candidate=only));return
 if collect:
  rows=previous.drop_duplicates(['candidate','service','seed','horizon']).to_dict('records');cv=previous_cv.drop_duplicates(['candidate','service','horizon']).to_dict('records')
 frame=pd.DataFrame(rows)
 assert len(frame)==54 and frame.candidate.nunique()==6,'Wait for every declared model/service/seed/horizon'
 frame.to_csv(DEST/'validation_metrics.csv',index=False);pd.DataFrame(cv).to_csv(DEST/'cv.csv',index=False)
 ranking=frame.groupby('candidate').normalized_MAE.mean().sort_values();ranking.to_csv(DEST/'ranking_by_May.csv')
 selected=ranking.index[0];write(DEST/'selection.json',dict(selected=selected,settings=CONFIGS[selected],primary_seed=42,robustness_seed=73,objective='mean normalized MAE of horizons1/3/6 across services; mean both seeds for graph candidates',June_used=False))
 print('MULTI LOCKED',selected,flush=True)
 results=[]
 # Test all declared families for transparent comparison, preserving the locked selection.
 for name,cfg in CONFIGS.items():
  for service,p in panels.items():
   p.graph(p.train_end)
   for seed in ([42,73] if cfg['kind']=='graph' else [42]):
    model=joblib.load(DEST/'models'/f'{service}_{name}_seed{seed}.joblib')
    t=p.origins('test',6);pred,lo,hi=predict(model,p,t);save_predictions(name,p,t,pred,lo,hi,'test',seed)
    results.extend(evaluate(name,p,t,pred,'test',seed))
 pd.DataFrame(results).to_csv(DEST/'test_metrics.csv',index=False)
 # Fair common-origin incumbent at h1, never compare its full-month score to shortened multi-origin scores.
 incumbent=[]
 for service,p in panels.items():
  for part in ['validation','test']:
   t=p.origins(part,6);table=p.keys(t).merge(old_predictions(service,part),on=['target_hour','zone_id'],validate='one_to_one')
   incumbent.append(dict(candidate='RF_Chronos50_original_h1',service=service,split=part,horizon=1,**score(table.y_true,table.y_pred)))
 pd.DataFrame(incumbent).to_csv(DEST/'incumbent_common_origins.csv',index=False)
 write(DEST/'status.json',dict(status='completed',selected=selected));print('MULTI COMPLETE',selected,flush=True)

if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser();parser.add_argument('--only',choices=list(CONFIGS));parser.add_argument('--collect',action='store_true');args=parser.parse_args()
 limits()
 with threadpool_limits(limits=4):run(args.only,args.collect)
