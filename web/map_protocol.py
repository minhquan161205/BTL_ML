"""Shared historical-map contract. Every supplied observation precedes the forecast origin."""
from pathlib import Path
from datetime import datetime,timedelta
from zoneinfo import ZoneInfo
from functools import lru_cache
import hashlib,json,math

ROOT=Path(__file__).resolve().parents[1]
ADV=ROOT/'Mo_hinh/10_Advanced_Upgrade/Ket_qua_20261223'
NY=ZoneInfo('America/New_York')
class MapError(ValueError):pass

def saved_day(service,date,horizon):
 """Read-only replay chart by target hour; never called by inference mode."""
 import re
 import pandas as pd
 if service not in ['yellow','green'] or not isinstance(date,str) or not re.fullmatch(r'2023-(05-\d{2}|06-\d{2})',date):raise MapError('Ngày biểu đồ không hợp lệ.')
 try:start=pd.Timestamp(date,tz='America/New_York')
 except ValueError:raise MapError('Ngày biểu đồ không hợp lệ.') from None
 if horizon not in [1,3,6]:raise MapError('Đích biểu đồ không hợp lệ.')
 hours=pd.date_range(start,periods=24,freq='h');part='validation' if start.month==5 else 'test'
 multi,blend,_=stored(service,part);f=panel(service).set_index(['target_hour','zone_id']);rows=[]
 for t in hours:
  for z in zones(service):
   origin=t-pd.Timedelta(hours=horizon-1);key=(origin,z);prediction=None
   if horizon==1 and key in blend.index:prediction=float(blend.loc[key,'y_pred'])
   elif horizon!=1 and key in multi.index:prediction=float(multi.loc[key,f'y_pred_h{horizon}'])
   rows.append(dict(target_hour=t.isoformat(),zone_id=z,actual=int(f.loc[(t,z),'pickup_count']),y_pred=prediction))
 return dict(service=service,date=date,horizon=horizon,mode='saved',rows=rows,source='stored_predictions_by_target_hour')

def sha(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def request(service,origin):
 if service not in ['yellow','green']:raise MapError('Chọn Yellow hoặc Green Taxi.')
 if not isinstance(origin,str) or len(origin)>40:raise MapError('Giờ dự báo không hợp lệ.')
 try:t=datetime.fromisoformat(origin.replace('Z','+00:00'))
 except ValueError:raise MapError('Giờ dự báo không đúng định dạng.') from None
 if t.tzinfo is None:raise MapError('Giờ dự báo phải có múi giờ New York.')
 t=t.astimezone(NY)
 if t.minute or t.second or t.microsecond:raise MapError('Chọn thời điểm tròn giờ.')
 if not datetime(2023,5,1,tzinfo=NY)<=t<datetime(2023,7,1,tzinfo=NY):raise MapError('Demo dùng dữ liệu tháng5–6/2023.')
 if (t+timedelta(hours=5)).month!=t.month:raise MapError('Ngày cuối tháng chỉ chọn tới18:00 để đủ sáu giờ đích trong cùng tháng.')
 return service,t

@lru_cache(maxsize=2)
def zones(service):
 import pandas as pd
 values=tuple(sorted(map(int,pd.read_csv(ROOT/f'Chuan_bi_chung/03_Chon_khu_vuc/Ket_qua/{service}_selected_zones.csv').zone_id)))
 if len(values)!=10 or len(set(values))!=10:raise MapError('Danh sách vùng của mô hình không hợp lệ.')
 return values

@lru_cache(maxsize=2)
def panel(service):
 import pandas as pd
 file=ROOT/f'Chuan_bi_chung/03_Chon_khu_vuc/Ket_qua/{service}_selected_hourly.parquet'
 f=pd.read_parquet(file,columns=['target_hour','zone_id','pickup_count']).sort_values(['target_hour','zone_id']).reset_index(drop=True)
 if f.duplicated(['target_hour','zone_id']).any() or f.isna().any().any():raise MapError('Lịch sử taxi thiếu hoặc trùng dữ liệu.')
 return f

def history(service,origin):
 import pandas as pd
 f=panel(service);prefix=f.loc[f.target_hour<origin].copy();expected=pd.date_range(pd.Timestamp('2023-01-01',tz='America/New_York'),pd.Timestamp(origin).tz_convert('America/New_York'),freq='h',inclusive='left')
 wide=prefix.pivot(index='target_hour',columns='zone_id',values='pickup_count')
 if not wide.index.tz_convert('UTC').equals(expected.tz_convert('UTC')) or tuple(wide.columns)!=zones(service) or wide.isna().any().any():raise MapError('Lịch sử trước giờ dự báo chưa đầy đủ10 vùng.')
 if (wide.to_numpy()<0).any():raise MapError('Lịch sử số lượt đón không hợp lệ.')
 return prefix

def recent_history(service,origin):
 f=panel(service);f=f.loc[(f.target_hour<origin)&(f.target_hour>=origin-timedelta(hours=24))]
 return [dict(target_hour=r.target_hour.isoformat(),zone_id=int(r.zone_id),pickup_count=int(r.pickup_count)) for r in f.itertuples()]

@lru_cache(maxsize=1)
def model_version():
 paths=['Mo_hinh/07_Strong_Models/download_manifest.json','Mo_hinh/10_Advanced_Upgrade/Ket_qua_20261223/multihorizon/overall_selection.json',
        'Mo_hinh/10_Advanced_Upgrade/forecaster.py','Mo_hinh/10_Advanced_Upgrade/common.py','Mo_hinh/09_RF_Chronos_Validation/ensemble.py','runtime/map_worker.py','web/map_protocol.py']
 return hashlib.sha256(json.dumps({p:sha(ROOT/p) for p in paths},sort_keys=True).encode()).hexdigest()

def cache_key(service,origin):
 source=ROOT/f'Chuan_bi_chung/03_Chon_khu_vuc/Ket_qua/{service}_selected_hourly.parquet'
 return hashlib.sha256((service+'|'+origin.isoformat()+'|'+model_version()+'|'+sha(source)).encode()).hexdigest()

def validate_result(data,service,origin,mode):
 if data.get('service')!=service or data.get('origin')!=origin.isoformat() or data.get('mode')!=mode:raise MapError('Phạm vi kết quả không khớp yêu cầu.')
 rows=data.get('rows',[])
 if len(rows)!=60:raise MapError('Kết quả cần đủ10 vùng ×6 giờ.')
 for h in range(1,7):
  part=[r for r in rows if r.get('horizon')==h]
  if sorted(r.get('zone_id') for r in part)!=list(zones(service)):raise MapError('Kết quả thiếu hoặc trùng vùng.')
  for r in part:
   if r.get('target_hour')!=(origin+timedelta(hours=h-1)).isoformat():raise MapError('Giờ đích không đúng horizon.')
   if not isinstance(r.get('y_pred'),(int,float)) or not math.isfinite(r['y_pred']) or r['y_pred']<0:raise MapError('Dự báo không hợp lệ.')
   expected='RF_Chronos50_original' if h==1 else 'Chronos_direct6'
   if r.get('model')!=expected:raise MapError('Kết quả không dùng đúng chính sách mô hình đã chốt.')
   lo,hi=r.get('lower90'),r.get('upper90')
   if h!=1 and (lo is not None or hi is not None):raise MapError('Không dùng khoảng một giờ cho đích xa hơn.')
   if lo is not None or hi is not None:
    if lo is None or hi is None or not all(math.isfinite(v) for v in [lo,hi]) or not 0<=lo<=r['y_pred']<=hi:raise MapError('Khoảng dự báo không hợp lệ.')
   if mode=='inference' and any(k in r for k in ['actual','y_true','pickup_count']):raise MapError('Kết quả suy luận không được kèm nhãn giờ đích.')
 recent=data.get('history',[])
 if len(recent)!=240:raise MapError('Thiếu lịch sử24 giờ để hiển thị.')
 seen=set()
 for r in recent:
  t=datetime.fromisoformat(r['target_hour'])
  if not origin-timedelta(hours=24)<=t<origin or r['zone_id'] not in zones(service):raise MapError('Lịch sử hiển thị vượt thời điểm dự báo.')
  key=(t,r['zone_id']);value=r.get('pickup_count')
  if key in seen or t.minute or t.second or t.microsecond or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0 or value!=int(value):raise MapError('Lịch sử hiển thị bị trùng hoặc không hợp lệ.')
  seen.add(key)
 return data

@lru_cache(maxsize=4)
def stored(service,part):
 import pandas as pd
 multi=pd.read_parquet(ADV/f'multihorizon/predictions/{service}_Chronos_direct6_seed42_{part}.parquet').set_index(['target_hour','zone_id'])
 blend=pd.read_parquet(ROOT/f'Mo_hinh/07_Strong_Models/Ket_qua_blend_20261222/predictions/{service}_{part}.parquet').set_index(['target_hour','zone_id'])
 intervals=pd.read_parquet(ADV/f'intervals/predictions/{service}_{part}_90.parquet').set_index(['target_hour','zone_id'])
 if not all(f.index.is_unique for f in [multi,blend,intervals]):raise MapError('Bảng dự báo lưu sẵn bị trùng khóa.')
 return multi,blend,intervals

def saved_forecast(service,origin):
 service,origin=request(service,origin);part='validation' if origin.month==5 else 'test'
 multi,blend,intervals=stored(service,part);rows=[]
 for h in range(1,7):
  for z in zones(service):
   key=(origin,z)
   try:m=multi.loc[key];b=blend.loc[key];q=intervals.loc[key]
   except KeyError:raise MapError('Chưa có dự báo lưu sẵn cho giờ này.') from None
   rows.append(dict(horizon=h,zone_id=z,target_hour=(origin+timedelta(hours=h-1)).isoformat(),y_pred=float(b.y_pred if h==1 else m[f'y_pred_h{h}']),actual=float(b.y_true if h==1 else m[f'y_true_h{h}']),model='RF_Chronos50_original' if h==1 else 'Chronos_direct6',lower90=float(q.lower) if h==1 else None,upper90=float(q.upper) if h==1 else None,interval_status='historical_empirical_90' if h==1 else 'not_calibrated_for_this_horizon'))
 data=dict(service=service,origin=origin.isoformat(),mode='saved',source='stored_predictions',model_version=model_version(),rows=rows,history=recent_history(service,origin),cached=False)
 return validate_result(data,service,origin,'saved')
