"""Reproduce missing F1 baselines using fixed recorded recipes; never tune or replace results.

Default: replay the reproduced checkpoints. --rebuild explicitly fits Jan-Apr only,
and publishes a separate runtime copy only when every May prediction matches the
previously published six-decimal reference. Original member artifacts stay intact.
"""
from pathlib import Path
import argparse,hashlib,json,sys,warnings
import numpy as np
import pandas as pd
import joblib,sklearn
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import InconsistentVersionWarning
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1];STEP=ROOT/'Chuan_bi_chung/05_Chia_tap_va_tien_xu_ly'
sys.path.insert(0,str(STEP))
from split_data import load_split
from preprocessing import make_model_pipeline
OUT=ROOT/'runtime/basic_f1';TEMP=ROOT/'outputs/audit_20261223/basic_reproduction'

def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--rebuild',action='store_true');args=parser.parse_args()
 snapshot=ROOT/'web/static/comparison-data.js';web=json.loads(snapshot.read_text(encoding='utf8').split('=',1)[1].rstrip(';\n'));checks=[];fitted=0
 if sklearn.__version__!='1.8.0':raise RuntimeError('Use the pinned web/core sklearn1.8 environment')
 previous=json.loads((OUT/'manifest.json').read_text(encoding='utf8')) if (OUT/'manifest.json').exists() else None
 if not args.rebuild and previous is None:raise RuntimeError('No reproduced baselines yet; run once with --rebuild')
 for service in ['yellow','green']:
  paths={part:STEP/f'Ket_qua/{service.title()}/{folder}/{service}_{part}.parquet' for part,folder in [('train','01_Train'),('validation','02_Validation')]}
  X,y,_=load_split(paths['train']);V,truth,keys=load_split(paths['validation']);published=web['panels'][service]['validation']
  np.testing.assert_array_equal(truth,published['y']);assert len(X)==27110 and len(V)==7440
  for name in ['linear','forest']:
   file=OUT/f'{service}_{name}.joblib';summary=pd.read_csv(OUT/'rf_v1_reference.csv')
   rf=summary.loc[summary.service.eq(service)&summary.group.eq('F1')].iloc[0]
   recipe=dict(fit_intercept=True) if name=='linear' else dict(n_estimators=int(rf.n_estimators),min_samples_leaf=int(rf.min_samples_leaf),max_depth=None,random_state=42,n_jobs=1)
   if args.rebuild and not file.exists():
    fitted+=1
    estimator=LinearRegression(**recipe) if name=='linear' else RandomForestRegressor(**recipe)
    model=make_model_pipeline(estimator,'F1','linear' if name=='linear' else 'tree')
    with threadpool_limits(limits=2):model.fit(X,y)
   else:
    if previous is not None:assert sha(file)==previous['artifacts'][file.name]
    with warnings.catch_warnings():warnings.simplefilter('error',InconsistentVersionWarning);model=joblib.load(file)
   with threadpool_limits(limits=2):prediction=np.maximum(model.predict(V),0)
   np.testing.assert_allclose(prediction,published['series'][name+'_basic'],rtol=0,atol=6e-7)
   expected=next(r for r in web['basic'] if r['service']==service and r['model']==name);error=prediction-truth
   np.testing.assert_allclose([abs(error).mean(),np.sqrt(np.mean(error**2))],[expected['MAE'],expected['RMSE']],rtol=0,atol=1e-7)
   if args.rebuild:
    TEMP.mkdir(parents=True,exist_ok=True);candidate=TEMP/file.name;joblib.dump(model,candidate,compress=3)
    with warnings.catch_warnings():warnings.simplefilter('error',InconsistentVersionWarning);fresh=joblib.load(candidate)
    np.testing.assert_allclose(np.maximum(fresh.predict(V),0),prediction,atol=1e-10,rtol=0)
    OUT.mkdir(parents=True,exist_ok=True)
    if not file.exists():file.write_bytes(candidate.read_bytes())
    table=keys[['target_hour','zone_id']].copy();table['y_true']=truth.to_numpy();table['y_pred']=prediction;table.to_parquet(OUT/f'{service}_{name}_validation.parquet',index=False)
   checks.append(dict(service=service,model=name,rows=len(V),MAE=float(abs(error).mean()),RMSE=float(np.sqrt(np.mean(error**2))),max_difference_vs_published_round6=float(abs(prediction-np.array(published['series'][name+'_basic'])).max()),recipe=recipe,train_sha256=sha(paths['train']),validation_sha256=sha(paths['validation'])))
   print('PASS',service,name,'published May predictions matched',flush=True)
 report=dict(status='PASS',kind='reproduced_equivalent_baselines_not_original_bytes',sklearn=sklearn.__version__,train_scope='January-April2023 only',validation_role='Per-sample tolerance6e-7 against fixed published round6 reference, metrics tolerance1e-7; no parameter selection',test_used=False,hyperparameter_search=False,original_artifacts_modified=False,models_fitted_this_run=fitted,checks=checks,artifacts={p.name:sha(p) for p in OUT.glob('*.joblib')})
 (OUT/'manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8');print('PASS four reproduced F1 baselines; original results unchanged')

if __name__=='__main__':main()
