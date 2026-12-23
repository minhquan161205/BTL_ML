"""Export a separate sklearn1.8 inference copy; original1.7 checkpoints stay unchanged.

No fitting. A fresh native SplineTransformer receives only its learned basis,
knots and feature dimensions. The exporter records version warnings and rejects
the export unless all saved May/June predictions match within1e-7.
"""
from pathlib import Path
import copy,hashlib,inspect,json,sys,warnings
import joblib,numpy as np,pandas as pd,sklearn
from sklearn.preprocessing import SplineTransformer
from sklearn.exceptions import InconsistentVersionWarning
from scipy.interpolate import BSpline
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1];MODEL=ROOT/'Mo_hinh/01_Linear_Regression';STEP=ROOT/'Chuan_bi_chung/05_Chia_tap_va_tien_xu_ly'
sys.path[:0]=[str(ROOT),str(MODEL),str(STEP)]
from split_data_v2 import load_split_v2

def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rebuild_splines(obj,seen=None):
 seen={} if seen is None else seen
 if id(obj) in seen:return seen[id(obj)]
 if isinstance(obj,SplineTransformer):
  params={k:getattr(obj,k) for k in inspect.signature(SplineTransformer).parameters if hasattr(obj,k)}
  result=SplineTransformer(**params)
  for name in ['bsplines_','n_features_in_','n_features_out_','feature_names_in_']:
   if not hasattr(obj,name):continue
   if name=='bsplines_':
    splines=[]
    for old in obj.bsplines_:
     state=vars(old)
     t=state['_t'] if '_t' in state else state['t'];c=state['_c'] if '_c' in state else state['c']
     splines.append(BSpline(np.asarray(t).copy(),np.asarray(c).copy(),old.k,extrapolate=old.extrapolate,axis=old.axis))
    setattr(result,name,splines)
   else:setattr(result,name,copy.deepcopy(getattr(obj,name)))
  seen[id(obj)]=result;return result
 seen[id(obj)]=obj
 if isinstance(obj,list):
  for i,v in enumerate(obj):obj[i]=rebuild_splines(v,seen)
 elif isinstance(obj,tuple):
  result=tuple(rebuild_splines(v,seen) for v in obj);seen[id(obj)]=result;return result
 elif isinstance(obj,dict):
  for k,v in obj.items():obj[k]=rebuild_splines(v,seen)
 elif hasattr(obj,'__dict__') and not isinstance(obj,type) and obj.__class__.__module__.startswith(('sklearn','linear_basis')):
  for k,v in list(vars(obj).items()):setattr(obj,k,rebuild_splines(v,seen))
 return obj

def main():
 if sklearn.__version__!='1.8.0':raise RuntimeError('Export requires sklearn1.8.0')
 out=ROOT/'runtime/linear_1_8';out.mkdir(parents=True,exist_ok=True)
 base=MODEL/'Ket_qua_v2';original=json.loads((base/'Test_thang_6/manifest.json').read_text(encoding='utf8'));rows=[];sources={};notes=[]
 for service in ['yellow','green']:
  run=base/service.title()/original['run_id'];source=run/'pipeline.joblib';key=source.relative_to(ROOT).as_posix()
  assert sha(source)==original['input_sha256'][key],f'Untrusted source checkpoint {key}'
  sources[key]=sha(source)
  with warnings.catch_warnings(record=True) as caught:
   warnings.simplefilter('always',InconsistentVersionWarning);old=joblib.load(source)
  notes.extend(str(w.message) for w in caught)
  migrated=rebuild_splines(copy.deepcopy(old));file=out/f'{service}.joblib';joblib.dump(migrated,file,compress=3)
  with warnings.catch_warnings():
   warnings.simplefilter('error',InconsistentVersionWarning);model=joblib.load(file)
   for part,folder in [('validation','02_Validation'),('test','03_Test')]:
    X,y,keys=load_split_v2(STEP/'Ket_qua_v2'/service.title()/folder/f'{service}_{part}.parquet')
    saved=pd.read_parquet(run/'validation_predictions.parquet' if part=='validation' else base/'Test_thang_6'/f'{service}_test.parquet')
    ref=keys[['target_hour','zone_id']].copy();ref['label']=y.to_numpy();f=ref.merge(saved,on=['target_hour','zone_id'],validate='one_to_one');np.testing.assert_array_equal(f.label,f.y_true)
    pred=model.predict(X);np.testing.assert_allclose(pred,f.y_pred,atol=1e-7,rtol=0)
    assert np.isfinite(pred).all() and (pred>=0).all()
    e=pred-y.to_numpy();rows.append(dict(service=service,split=part,n=len(pred),MAE=float(np.abs(e).mean()),RMSE=float(np.sqrt((e*e).mean())),max_difference=float(np.abs(pred-f.y_pred).max())))
  assert sha(source)==sources[key]
 manifest=dict(status='ready',runtime_sklearn=sklearn.__version__,source_sklearn='1.7.0',fit_calls=0,original_checkpoints_unchanged=True,scope='Functional migration against stored29,280 predictions; not new holdout or generalization validation',method='Fresh native1.8 SplineTransformer with preserved fitted B-splines/knots/dimensions; retained preprocessing and linear coefficients; separate serialized inference copies',source_sha256=sources,output_sha256={p.name:sha(p) for p in out.glob('*.joblib')},recorded_import_warnings=sorted(set(notes)),checks=rows)
 manifest['source_code_sha256']={'Mo_hinh/01_Linear_Regression/linear_basis_v2.py':sha(MODEL/'linear_basis_v2.py')}
 manifest['method']+='; native SciPy BSpline rebuilt from original t/c/k/extrapolate/axis arrays'
 (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
 print(json.dumps(dict(status='ready',rows=sum(r['n'] for r in rows),max_difference=max(r['max_difference'] for r in rows),fit_calls=0),ensure_ascii=False))

if __name__=='__main__':
 with threadpool_limits(limits=2):main()
