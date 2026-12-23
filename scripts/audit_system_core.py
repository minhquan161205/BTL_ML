"""Read-only full-system audit. Never fits or rewrites data/checkpoints."""
from pathlib import Path
import ast,hashlib,json,sys,traceback,importlib.util
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/audit_20261223';OUT.mkdir(parents=True,exist_ok=True)
STEP=ROOT/'Chuan_bi_chung/05_Chia_tap_va_tien_xu_ly';UP=ROOT/'Mo_hinh/10_Advanced_Upgrade'
sys.path[:0]=[str(ROOT),str(STEP),str(ROOT/'Mo_hinh/02_Ridge_Regression'),str(ROOT/'Chuan_bi_chung/06_Baseline_va_danh_gia')]
from split_data import load_split,get_cv_indices
from split_data_v2 import load_split_v2

checks=[]
def check(name,fn):
 try:
  detail=fn();checks.append(dict(check=name,status='PASS',detail=detail));print('PASS',name,flush=True)
 except Exception as e:
  checks.append(dict(check=name,status='FAIL',error=str(e),traceback=traceback.format_exc()));print('FAIL',name,str(e),flush=True)
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def stat(y,p):
 e=np.asarray(p,dtype=float)-np.asarray(y,dtype=float);assert np.isfinite(e).all()
 return np.abs(e).mean(),np.sqrt(np.mean(e*e))
def payload(name):return json.loads((ROOT/'web/static'/name).read_text(encoding='utf8').split('=',1)[1].rstrip(';\n'))

def syntax():
 files=[];notebook_cells=0;notebook_non_python=[]
 for folder in ['Chuan_bi_chung','Mo_hinh','scripts','web']:
  for p in (ROOT/folder).rglob('*.py'):
   if '__pycache__' not in p.parts:ast.parse(p.read_text(encoding='utf-8-sig'),filename=str(p));files.append(p)
 for folder in ['Chuan_bi_chung','Mo_hinh']:
  for nb in (ROOT/folder).rglob('*.ipynb'):
   if '.ipynb_checkpoints' in nb.parts:continue
   for i,cell in enumerate(json.loads(nb.read_text(encoding='utf-8-sig')).get('cells',[])):
    if cell.get('cell_type')!='code':continue
    source=''.join(cell.get('source',[]));lines=source.splitlines()
    if lines and lines[0].lstrip().startswith('%%'):
     notebook_non_python.append(str(nb.relative_to(ROOT))+':'+str(i));continue
    source='\n'.join('# notebook magic: '+line if line.lstrip().startswith(('%','!')) else line for line in lines)
    ast.parse(source,filename=str(nb)+':cell'+str(i));notebook_cells+=1
 return dict(python_files=len(files),notebook_python_cells=notebook_cells,non_python_cells_skipped=notebook_non_python)

def raw_counts():
 results=[]
 for service in ['yellow','green']:
  hours=pd.date_range('2023-01-01','2023-07-01',freq='h',inclusive='left',tz='America/New_York')
  counts=np.zeros((len(hours),263),dtype=np.int64)
  pickup=('tpep' if service=='yellow' else 'lpep')+'_pickup_datetime'
  for month in range(1,7):
   path=ROOT/f'data_{service}/{service}_tripdata_2023-{month:02}.parquet';pf=pq.ParquetFile(path);kept=0
   start=pd.Timestamp(2023,month,1);end=start+pd.offsets.MonthBegin(1)
   for batch in pf.iter_batches(batch_size=200000,columns=[pickup,'PULocationID']):
    f=batch.to_pandas();clock=pd.to_datetime(f[pickup],errors='coerce');zone=pd.to_numeric(f.PULocationID,errors='coerce')
    local=clock.where(clock.ge(start)&clock.lt(end)).dt.tz_localize('America/New_York',nonexistent='NaT',ambiguous='NaT')
    good=local.notna()&zone.between(1,263)&zone.eq(zone.round())
    index=hours.get_indexer(local[good].dt.floor('h'));assert (index>=0).all();z=zone[good].to_numpy(dtype=int)-1
    counts+=np.bincount(index*263+z,minlength=counts.size).reshape(counts.shape);kept+=int(good.sum())
   results.append(dict(service=service,month=month,raw_rows=pf.metadata.num_rows,kept=kept,sha256=sha(path)))
   print('RAW COUNT',service,month,pf.metadata.num_rows,flush=True)
  saved=pd.read_parquet(ROOT/f'Chuan_bi_chung/02_Lam_sach_du_lieu/Ket_qua/{service}_hourly.parquet')
  wide=saved.pivot(index='target_hour',columns='zone_id',values='pickup_count').sort_index()
  assert wide.index.equals(hours) and wide.shape==(4343,263);np.testing.assert_array_equal(counts,wide.to_numpy())
  jan=counts[hours.month==1].sum(0);expected=np.argsort(-jan,kind='stable')[:10]+1
  selected=pd.read_csv(ROOT/f'Chuan_bi_chung/03_Chon_khu_vuc/Ket_qua/{service}_selected_zones.csv').zone_id.to_numpy()
  np.testing.assert_array_equal(np.sort(expected),np.sort(selected))
 return results

def features_splits():
 details=[]
 for service in ['yellow','green']:
  hourly=pd.read_parquet(ROOT/f'Chuan_bi_chung/03_Chon_khu_vuc/Ket_qua/{service}_selected_hourly.parquet').sort_values(['zone_id','target_hour'])
  parts={}
  for version,base,suffix in [('F1','Ket_qua',''),('F2','Ket_qua_v2','_v2')]:
   all_parts=[]
   for part,folder,month,n in [('train','01_Train',None,27110),('validation','02_Validation',5,7440),('test','03_Test',6,7200)]:
    f=pd.read_parquet(STEP/base/service.title()/folder/f'{service}_{part}.parquet').sort_values(['target_hour','zone_id']).reset_index(drop=True)
    assert len(f)==n and not f.duplicated(['target_hour','zone_id']).any()
    assert set(f.target_hour.dt.month)==({1,2,3,4} if month is None else {month})
    all_parts.append(f);parts[(version,part)]=f
   united=pd.concat(all_parts,ignore_index=True).sort_values(['target_hour','zone_id']).reset_index(drop=True)
   source=pd.read_parquet(ROOT/f'Chuan_bi_chung/04_Tao_dac_trung/{base}/{service}_features_ready{suffix}.parquet').sort_values(['target_hour','zone_id']).reset_index(drop=True)
   pd.testing.assert_frame_equal(united,source,check_dtype=False)
   train=parts[(version,'train')];folds=get_cv_indices(train)
   for fold,(a,b) in enumerate(folds,1):
    for name,indices in [('train',a),('validation',b)]:
     f=pd.read_parquet(STEP/base/service.title()/f'04_CV/Fold_{fold}/{service}_fold_{fold}_{name}.parquet').sort_values(['target_hour','zone_id']).reset_index(drop=True)
     pd.testing.assert_frame_equal(f,train.iloc[indices].reset_index(drop=True),check_dtype=False)
   details.append(dict(service=service,features=version,main_rows=[len(f) for f in all_parts],cv_folds=3))
  expected=hourly.copy()
  for lag in [1,2,24,168]:expected[f'lag_{lag}']=expected.groupby('zone_id').pickup_count.shift(lag)
  expected['rolling_mean_24']=expected.groupby('zone_id').pickup_count.transform(lambda v:v.shift(1).rolling(24,min_periods=24).mean())
  expected['rolling_std_24']=expected.groupby('zone_id').pickup_count.transform(lambda v:v.shift(1).rolling(24,min_periods=24).std())
  expected=expected.set_index(['target_hour','zone_id'])
  for part in ['train','validation','test']:
   f=parts[('F1',part)];g=parts[('F2',part)];key=f.set_index(['target_hour','zone_id']).index
   np.testing.assert_array_equal(f.pickup_count,expected.loc[key].pickup_count)
   for col in ['pickup_count','lag_1','lag_2','lag_24','lag_168','rolling_mean_24']:
    np.testing.assert_allclose(f[col].to_numpy(float),g[col].to_numpy(float),rtol=0,atol=1e-12)
    np.testing.assert_allclose(f[col].to_numpy(float),expected.loc[key,col].to_numpy(float),rtol=0,atol=1e-12)
   np.testing.assert_allclose(g.rolling_std_24.to_numpy(float),expected.loc[key,'rolling_std_24'].to_numpy(float),atol=1e-9,rtol=1e-9)
 return details

def ridge_replay():
 import joblib
 folder=ROOT/'Mo_hinh/02_Ridge_Regression/Ket_qua';results=[]
 for service in ['yellow','green']:
  for feature in ['F1','F2']:
   model=joblib.load(folder/f'mo_hinh/{service}_{feature}.joblib')
   for part,kind in [('validation','02_Validation')]+([('test','03_Test')] if feature=='F2' else []):
    base='Ket_qua' if feature=='F1' else 'Ket_qua_v2';loader=load_split if feature=='F1' else load_split_v2
    X,y,keys=loader(STEP/base/service.title()/kind/f'{service}_{part}.parquet')
    saved=pd.read_parquet(folder/f'du_doan/{service}_{feature if part=="validation" else "test"}.parquet').sort_values(['target_hour','zone_id']).reset_index(drop=True)
    pd.testing.assert_frame_equal(keys[['target_hour','zone_id']].reset_index(drop=True),saved[['target_hour','zone_id']],check_dtype=False)
    np.testing.assert_array_equal(y,saved.y_true)
    pred=np.maximum(model.predict(X),0);np.testing.assert_allclose(pred,saved.y_pred,atol=1e-7,rtol=0)
    mae,rmse=stat(y,pred);results.append(dict(service=service,features=feature,split=part,MAE=mae,RMSE=rmse,max_difference=float(np.abs(pred-saved.y_pred).max())))
 return results

def web_results():
 d=payload('comparison-data.js');u=payload('upgrades-data.js');n=0
 for service in ['yellow','green']:
  for part in ['validation','test']:
   p=d['panels'][service][part];a=u['panels'][service][part]
   np.testing.assert_array_equal(p['y'],a['actual'])
   for r in [r for r in d['results'] if r['service']==service and r['split']==part]:
    pred=p['series'][r['model']];mae,rmse=stat(p['y'],pred);np.testing.assert_allclose([mae,rmse],[r['MAE'],r['RMSE']],atol=6e-7,rtol=0);n+=1
   np.testing.assert_allclose(p['series']['bonus'],a['point'],atol=1e-6,rtol=0)
   interval=pd.read_parquet(UP/f'Ket_qua_20261223/intervals/predictions/{service}_{part}_90.parquet').sort_values(['target_hour','zone_id'])
   for web,source in [('lower90','lower'),('upper90','upper')]:np.testing.assert_allclose(a[web],interval[source],atol=6e-7,rtol=0)
 for r in d['basic']:
  p=d['panels'][r['service']]['validation'];mae,rmse=stat(p['y'],p['series'][r['model']+'_basic']);np.testing.assert_allclose([mae,rmse],[r['MAE'],r['RMSE']],atol=6e-7,rtol=0);n+=1
 for r in u['multi']:
  f=pd.read_parquet(UP/f'Ket_qua_20261223/multihorizon/predictions/{r["service"]}_{r["candidate"]}_seed{r["seed"]}_{r["split"]}.parquet');h=r['horizon'];mae,rmse=stat(f[f'y_true_h{h}'],f[f'y_pred_h{h}'])
  np.testing.assert_allclose([mae,rmse],[r['MAE'],r['RMSE']],rtol=1e-9,atol=1e-9);assert len(f)==r['n'];n+=1
 for g in d['gallery']:assert (ROOT/'web/static/comparison-figures'/Path(g['image']).name).is_file()
 for g in u['figures']:assert (ROOT/'web/static/advanced-figures'/g['file']).is_file()
 return dict(metric_rows_recomputed=n,core_figures=len(d['gallery']),advanced_figures=len(u['figures']))

def main():
 with threadpool_limits(limits=2):
  for name,fn in [('Python syntax',syntax),('Raw pickups independently aggregated and January-only zones',raw_counts),('F1 F2 labels history splits CV',features_splits),('Four Ridge checkpoints and six forecasts',ridge_replay),('Web values core basic multi intervals figures',web_results)]:check(name,fn)
 native=ROOT/'runtime/linear_1_8/manifest.json';native_ready=native.exists() and json.loads(native.read_text(encoding='utf8')).get('status')=='ready'
 snapshot=ROOT/'Chuan_bi_chung/04_Tao_dac_trung/Nguon_F2/rebuild_receipt.json'
 warnings=[dict(issue='Original Linear1.7 runtime remains optional',native18_export_ready=native_ready,detail='Use runtime/linear.py with core1.8 when the native export is ready; original1.7 checkpoint replay is a separate legacy profile.'),dict(issue='F2 historical weather scope',detail='User confirmed same-hour historical aggregated weather/rainfall, not a weather forecast. Keep F2 for retrospective conditional evaluation; map policy does not use F2.'),dict(issue='Missing original F2 external CSVs',derived_snapshot_rebuild_available=snapshot.exists(),files=[name for name in ['nyc_taxi_zone_coordinates.csv','nyc_zone_weather_2023.csv'] if not (ROOT/name).exists()]),dict(issue='Retrospective evaluation',detail='June has been viewed repeatedly; Chronos pretraining overlap is unresolved.'),dict(issue='Browser QA is a separate check',detail='See web/map_resources/browser_verification.json for actual UI checks and source hashes. This core script checks data/models only.')]
 report=dict(status='FAIL' if any(r['status']=='FAIL' for r in checks) else 'PASS_WITH_LIMITATIONS',checks=checks,limitations=warnings,models_fitted=False,raw_or_checkpoints_modified=False)
 (OUT/'core_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
 print(report['status'],flush=True)
 if report['status']=='FAIL':raise SystemExit(1)

if __name__=='__main__':main()
