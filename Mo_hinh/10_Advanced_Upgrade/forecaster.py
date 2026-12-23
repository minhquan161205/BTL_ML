"""Application-ready six-hour adapter. No target labels are read for prediction."""
from common import *
import joblib,copy
sys.path.insert(0,str(ROOT/'Mo_hinh/09_RF_Chronos_Validation'))
from ensemble import validate_history,load_chronos,RFChronosForecaster
from run_multihorizon import predict as model_predict

class MultiHorizonForecaster:
 def __init__(self,service,chronos=None):
  self.panel=Panel(service);self.panel.graph(self.panel.train_end)
  self.service=service;self.selection=json.loads((OUT/'multihorizon/overall_selection.json').read_text(encoding='utf8'))
  self.name=self.selection['selected'];self.pipe=chronos;self.model=None
  if self.name in ['Chronos_direct6','RF_Chronos50_direct6']:
   if self.pipe is None:self.pipe=load_chronos()
   if self.name=='RF_Chronos50_direct6':self.model=joblib.load(OUT/f'multihorizon/models/{service}_RF_F1_seed42.joblib')
  else:self.model=joblib.load(OUT/f'multihorizon/models/{service}_{self.name}_seed42.joblib')
 def forecast(self,history,origin):
  # Mask a request-local copy. The frozen auxiliary history must survive later calls.
  p=copy.copy(self.panel)
  values,hours,origin=validate_history(history,origin,p.zones,pd.Timestamp('2023-01-01',tz='America/New_York'))
  i=p.hours.get_indexer([origin])[0]
  if i<p.train_end or i+5>=len(p.hours):raise ValueError('Origin must be May/June2023, with all six forecast hours before July1.')
  # Data after origin is physically masked before touching feature/model code.
  p.y=p.y.copy();p.all=p.all.copy();p.y[:i]=values;p.all[:i,p.target_indices]=values;p.y[i:]=0;p.all[i:]=0
  if self.name in ['Chronos_direct6','RF_Chronos50_direct6']:
   import torch
   with torch.inference_mode():
    q,_=self.pipe.predict_quantiles([values[-672:].T.astype('float32')],prediction_length=6,quantile_levels=[.1,.5,.9],batch_size=10,context_length=672,cross_learning=False,snap_integers=False,clip_nonnegative=True,context_upsampling=False,symmetric_averaging=True)
   pred=q[0].detach().cpu().float().numpy()[None,:,:,1]
   if self.model is not None:pred=(pred+model_predict(self.model,p,np.array([i]))[0])/2
  else:pred=model_predict(self.model,p,np.array([i]))[0]
  if pred.shape!=(1,10,6) or not np.isfinite(pred).all() or (pred<0).any():raise ValueError('Invalid forecast')
  rows=[]
  for h in range(6):
   for z,zone in enumerate(p.zones):rows.append(dict(service=self.service,origin=origin,target_hour=p.hours[i+h],horizon=h+1,zone_id=int(zone),y_pred=float(pred[0,z,h]),model=self.name))
  return pd.DataFrame(rows)

class TaxiForecastSystem:
 """One shared policy: retained champion for h1, selected direct model for h2–h6."""
 def __init__(self,service,chronos=None):
  self.service=service;self.multi=MultiHorizonForecaster(service,chronos)
  self.one=RFChronosForecaster(service,self.multi.pipe)
  if self.multi.pipe is None:self.multi.pipe=self.one.pipe
 def forecast(self,history,origin):
  origin=pd.Timestamp(origin)
  if origin.tzinfo is None:raise ValueError('Forecast time must be timezone-aware')
  origin=origin.tz_convert('America/New_York')
  future=self.multi.forecast(history,origin)
  point,_=self.one.forecast(history,origin)
  future.loc[future.horizon.eq(1),'y_pred']=point.sort_values('zone_id').y_pred.to_numpy()
  future.loc[future.horizon.eq(1),'model']='RF_Chronos50_original'
  # Intervals require a matching past forecast-error ledger. Never invent one for custom history.
  future['lower90']=np.nan;future['upper90']=np.nan
  future['interval_status']=np.where(future.horizon.eq(1),'requires_new_error_ledger','not_calibrated_for_this_horizon')
  p=Panel(self.service);i=p.hours.get_indexer([pd.Timestamp(origin)])[0]
  ordered=history.sort_values(['target_hour','zone_id'])
  if i>=0 and np.array_equal(ordered.pickup_count.to_numpy(),p.y[:i].ravel()):
   part='validation' if pd.Timestamp(origin).month==5 else 'test'
   ledger=pd.read_parquet(OUT/f'intervals/predictions/{self.service}_{part}_90.parquet',columns=['target_hour','zone_id','y_pred','lower','upper'])
   current=ledger.loc[ledger.target_hour.eq(pd.Timestamp(origin))].sort_values('zone_id')
   if len(current)==10:
    np.testing.assert_allclose(point.sort_values('zone_id').y_pred,current.y_pred,rtol=2e-5,atol=.002)
    future.loc[future.horizon.eq(1),'lower90']=current.lower.to_numpy();future.loc[future.horizon.eq(1),'upper90']=current.upper.to_numpy()
    future.loc[future.horizon.eq(1),'interval_status']='historical_empirical_90'
  return future

def main():
 import argparse
 parser=argparse.ArgumentParser();parser.add_argument('--service',choices=['yellow','green'],required=True);parser.add_argument('--history',required=True);parser.add_argument('--origin',required=True);parser.add_argument('--output',required=True);parser.add_argument('--mode',choices=['system','direct'],default='system');args=parser.parse_args()
 frame=pd.read_csv(args.history);frame['target_hour']=pd.to_datetime(frame.target_hour,utc=True).dt.tz_convert('America/New_York')
 model=TaxiForecastSystem(args.service) if args.mode=='system' else MultiHorizonForecaster(args.service)
 result=model.forecast(frame,args.origin);result.to_csv(args.output,index=False);print(result.to_string(index=False))

if __name__=='__main__':limits();main()
