"""Shared-service temporal OOF stacking and spatial residual ablations."""
from common import *
import time,joblib
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
from catboost import CatBoostRegressor
from strong_models import StrongRegressor,CONFIGURATIONS
from run_strong_benchmark import load,split
sys.path.insert(0,str(ROOT/'Mo_hinh/09_RF_Chronos_Validation'))
from ensemble import rf_path

META_CONFIGS={
 'ridge_1':dict(kind='ridge',alpha=1.,mode='pred'),
 'ridge_100':dict(kind='ridge',alpha=100.,mode='context'),
 'cat_residual_3':dict(kind='cat',depth=3,iterations=400,mode='context'),
 'cat_residual_4':dict(kind='cat',depth=4,iterations=600,mode='errors'),
 'cat_gate_3':dict(kind='gate',depth=3,iterations=500,mode='errors'),
 'cat_spatial_3':dict(kind='cat',depth=3,iterations=500,mode='spatial'),
 'cat_tri_3':dict(kind='cat',depth=3,iterations=500,mode='tri')}

def past_errors(error,zones):
 return {f'{kind}_{width}':values.groupby(zones).transform(lambda x:x.shift(1).rolling(width,min_periods=1).mean()).fillna(0)
  for width in [24,168] for kind,values in [('err',error),('abs',error.abs())]}

def tabm_oof(service):
 destination=OUT/'tabm_oof';destination.mkdir(exist_ok=True)
 X,y,k=load(service,'train')
 for fold,(a,b) in enumerate(split.get_cv_indices(k),1):
  file=destination/f'{service}_fold{fold}.parquet'
  if file.exists():continue
  print('TABM OOF',service,fold,flush=True);before=time.perf_counter()
  model=StrongRegressor(**CONFIGURATIONS['TabM_official_seasonal']).fit(X.iloc[a],y.iloc[a])
  frame=k.iloc[b][['target_hour','zone_id']].copy();frame['TabM']=model.predict(X.iloc[b]);frame.to_parquet(file,index=False)
  print('TABM OOF DONE',service,fold,round(time.perf_counter()-before,1),flush=True)

def component_frame(service,include_test=False):
 p=Panel(service);blocks=[]
 for fold in [1,2,3]:
  tab=pd.read_parquet(ROOT/f'Mo_hinh/09_RF_Chronos_Validation/Ket_qua_20261222/predictions/{service}_fold{fold}.parquet')
  tab=tab.merge(pd.read_parquet(OUT/f'tabm_oof/{service}_fold{fold}.parquet'),on=['target_hour','zone_id'],validate='one_to_one');tab['part']='oof';blocks.append(tab)
 model=joblib.load(ROOT/f'Mo_hinh/07_Strong_Models/Ket_qua_20261222/models/{service}_TabM_official_seasonal.joblib')
 train=load(service,'train');V=load(service,'validation')
 for part in (['validation','test'] if include_test else ['validation']):
  source=old_predictions(service,part)
  rf=(pd.read_parquet(rf_path(service).parent/'validation_predictions.parquet') if part=='validation' else pd.read_parquet(ROOT/f'Mo_hinh/04_Random_Forest/rf_v2/Ket_qua/Test_thang_6/{service}_test.parquet'))
  chrono=pd.read_parquet(ROOT/f"Mo_hinh/05_Chronos_3_Mini/Ket_qua_thuc_20261222/{service}_{'validation_672_joint_zones.parquet' if part=='validation' else 'test.parquet'}")
  rf=rf.sort_values(['target_hour','zone_id']).reset_index(drop=True);chrono=chrono.sort_values(['target_hour','zone_id']).reset_index(drop=True)
  for other in [rf,chrono]:pd.testing.assert_frame_equal(source[['target_hour','zone_id']],other[['target_hour','zone_id']],check_dtype=False)
  X,y,k=V if part=='validation' else load(service,'test')
  # Seasonal feature construction must retain all observed May history before June.
  inputs=X if part=='validation' else pd.concat([V[0],X],ignore_index=True)
  T=model.predict(inputs)[-len(X):]
  tab=source[['target_hour','zone_id','y_true']].copy();tab['RF']=rf.y_pred;tab['Chronos']=chrono.y_pred;tab['ensemble']=(tab.RF+tab.Chronos)/2;tab['TabM']=T;tab['part']=part;blocks.append(tab)
 frame=pd.concat(blocks,ignore_index=True).sort_values(['target_hour','zone_id']).reset_index(drop=True)
 all_features=[]
 for month,group in frame.groupby(frame.target_hour.dt.month,sort=True):
  origins=p.hours.get_indexer(pd.DatetimeIndex(group.target_hour.unique()).sort_values());assert (origins>=0).all()
  end=int(origins[0]) if month<=4 else p.train_end
  p.graph(end);own,_=p.features(origins,False,1);spatial,_=p.features(origins,True,1)
  scale=np.maximum(p.y[origins[:,None]-np.arange(1,169)[None,:]].mean(1),1).ravel()
  features=pd.DataFrame(own,columns=[f'own_{i}' for i in range(own.shape[1])],index=group.index)
  for i in range(own.shape[1],spatial.shape[1]):features[f'sp_{i}']=spatial[:,i]
  features['scale']=scale;features['service_green']=float(service=='green');all_features.append(features)
 features=pd.concat(all_features).sort_index();frame=pd.concat([frame,features],axis=1)
 for col in ['RF','Chronos','TabM']:
  frame[f'pred_{col}']=frame[col]/frame.scale
  error=(frame[col]-frame.y_true)/frame.scale
  for key,values in past_errors(error,frame.zone_id).items():
   kind,width=key.split('_');frame[f'{kind}_{col}_{width}']=values
 frame['spread']=(frame.RF-frame.Chronos)/frame.scale
 frame['service']=service
 return frame

def columns(frame,mode):
 cols=['pred_RF','pred_Chronos','spread','service_green']
 if mode!='pred':cols += [c for c in frame if c.startswith('own_')]
 if mode in ['errors','spatial','tri']:cols += [c for c in frame if c.startswith(('err_RF','err_Chronos','abs_RF','abs_Chronos'))]
 if mode=='spatial':cols += [c for c in frame if c.startswith('sp_')]
 if mode=='tri':cols += ['pred_TabM']+[c for c in frame if c.startswith(('err_TabM','abs_TabM'))]
 return cols

def fit(frame,settings):
 cols=columns(frame,settings['mode']);x=frame[cols].to_numpy();y=(frame.y_true-frame.ensemble)/frame.scale
 if settings['kind']=='ridge':
  model=make_pipeline(StandardScaler(),Ridge(alpha=settings['alpha'])).fit(x,y)
 else:
  model=CatBoostRegressor(loss_function='MAE',depth=settings['depth'],iterations=settings['iterations'],learning_rate=.03,l2_leaf_reg=20,thread_count=4,random_seed=42,verbose=False,allow_writing_files=False,has_time=True)
  weights=None
  if settings['kind']=='gate':
   diff=frame.Chronos-frame.RF;y=np.clip((frame.y_true-frame.RF)/diff.replace(0,np.nan),0,1).fillna(.5)
   weights=np.maximum(np.abs(diff)/frame.scale,1e-5)
  model.fit(x,y,sample_weight=weights)
 return dict(model=model,columns=cols,settings=settings)

def predict(artifact,frame):
 raw=artifact['model'].predict(frame[artifact['columns']].to_numpy())
 if artifact['settings']['kind']=='gate':return np.maximum(frame.RF+np.clip(raw,0,1)*(frame.Chronos-frame.RF),0).to_numpy()
 return np.maximum(frame.ensemble.to_numpy()+raw*frame.scale.to_numpy(),0)

def summarize(name,frame,pred,part):
 result=[]
 for service in ['yellow','green']:
  mask=frame.service.eq(service).to_numpy();group=frame.loc[mask];s=score(group.y_true,pred[mask]);ref=score(group.y_true,group.ensemble)['MAE']
  # Fixed per-service lag168 denominator from the matching source split.
  reference=load(service,part)[0].lag_168
  normalized=s['MAE']/float(np.abs(load(service,part)[1]-reference).mean())
  result.append(dict(candidate=name,service=service,split=part,normalized_MAE=normalized,incumbent_MAE=ref,gain_vs_50_50_pct=100*(1-s['MAE']/ref),**s))
 return result

def main():
 destination=OUT/'stacking';destination.mkdir(exist_ok=True);(destination/'models').mkdir(exist_ok=True);(destination/'predictions').mkdir(exist_ok=True)
 for service in ['yellow','green']:tabm_oof(service)
 frames={s:component_frame(s) for s in ['yellow','green']}
 frame=pd.concat(list(frames.values()),ignore_index=True).sort_values(['target_hour','service','zone_id']).reset_index(drop=True)
 frame.to_parquet(destination/'development_features.parquet',index=False)
 training=frame.loc[frame.part.eq('oof')].copy();val=frame.loc[frame.part.eq('validation')].copy();metrics=[];cv=[]
 for name,settings in META_CONFIGS.items():
  print('STACK',name,flush=True)
  prefix=training.loc[training.target_hour.dt.month<4];held=training.loc[training.target_hour.dt.month==4]
  check=fit(prefix,settings);out=predict(check,held)
  for s in ['yellow','green']:
   mask=held.service.eq(s).to_numpy();cv.append(dict(candidate=name,service=s,month=4,**score(held.loc[mask,'y_true'],out[mask])))
  model=fit(training,settings);joblib.dump(model,destination/'models'/f'{name}.joblib',compress=3)
  pred=predict(model,val);metrics.extend(summarize(name,val,pred,'validation'))
  tab=val[['service','target_hour','zone_id','y_true']].copy();tab['y_pred']=pred;tab.to_parquet(destination/'predictions'/f'{name}_validation.parquet',index=False)
  pd.DataFrame(metrics).to_csv(destination/'validation_metrics.csv',index=False);pd.DataFrame(cv).to_csv(destination/'cv.csv',index=False)
 ranking=pd.DataFrame(metrics).groupby('candidate').normalized_MAE.mean().sort_values();selected=ranking.index[0]
 write(destination/'selection.json',dict(selected=selected,settings=META_CONFIGS[selected],selection='May mean normalized MAE across both services',June_used=False,not_an_independent_holdout=True))
 print('STACK LOCKED',selected,flush=True)
 full=pd.concat([component_frame(s,True) for s in ['yellow','green']],ignore_index=True).sort_values(['target_hour','service','zone_id']).reset_index(drop=True)
 test=full.loc[full.part.eq('test')].copy();test.to_parquet(destination/'test_features.parquet',index=False)
 # Locked candidate only, plus fixed incumbent; no test-driven model changes.
 model=joblib.load(destination/'models'/f'{selected}.joblib');pred=predict(model,test)
 pd.DataFrame(summarize(selected,test,pred,'test')).to_csv(destination/'test_metrics.csv',index=False)
 tab=test[['service','target_hour','zone_id','y_true']].copy();tab['y_pred']=pred;tab.to_parquet(destination/'predictions'/f'{selected}_test.parquet',index=False)
 write(destination/'status.json',dict(status='completed',selected=selected))
 print('STACK COMPLETE',pd.read_csv(destination/'test_metrics.csv').to_dict('records'),flush=True)

if __name__=='__main__':
 limits()
 with threadpool_limits(limits=4):main()
