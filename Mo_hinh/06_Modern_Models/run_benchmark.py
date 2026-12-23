"""Run a fixed grid using train-only CV; select on May, score June once.

This experiment cannot rank models which were unavailable for execution.
"""
import argparse
from datetime import datetime,timezone
import hashlib
from importlib import import_module
from importlib.metadata import version
import json
from pathlib import Path
import sys
import time

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from modern_models import ModernRegressor,CONFIGURATIONS
split=import_module('Chuan_bi_chung.05_Chia_tap_va_tien_xu_ly.split_data')
ev=import_module('Chuan_bi_chung.06_Baseline_va_danh_gia.evaluation')
DATA=ROOT/'Chuan_bi_chung/05_Chia_tap_va_tien_xu_ly/Ket_qua'


def write(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def load(service,part):
    directory={'train':'01_Train','validation':'02_Validation','test':'03_Test'}[part]
    return split.load_split(DATA/service.capitalize()/directory/f'{service}_{part}.parquet')


def score(y,pred):return ev.regression_metrics(y,pred)


def main(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    (out/'models').mkdir();(out/'predictions').mkdir()
    manifest=dict(status='running',started_utc=datetime.now(timezone.utc).isoformat(),
        model_scope='Nine local offline configurations; NOT a ranking of all newest models.',
        unavailable_models=['Chronos-3 Mini','TabPFN-3.5','Mitra-v2','CatBoost','LightGBM','XGBoost'],
        unavailable_reason='Packages absent; DNS resolution fails for PyPI/Hugging Face/GitHub.',
        protocol=dict(train_months=[1,2,3,4],cv_folds=3,selection_month=5,test_month=6,
            selection='minimum mean(validation_MAE / lag_168_validation_MAE) across both services; tie by CV',
            same_configuration_both_services=True,no_May_refit=True,
            test_used_for_selection=False,early_stopping=False,feature_group='F1',
            seasonal_features='RF V2 causal features reused unchanged, pool=.5 days=112 smooth=.1 for both services',
            neural_implementation='Custom BatchEnsemble-MLP inspired by TabM; not the official TabM package.'),
        configurations=CONFIGURATIONS,packages={k:version(k) for k in ['numpy','pandas','scikit-learn','joblib','torch']},
        source_sha256={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE/'modern_models.py',Path(__file__).resolve(),ROOT/'Mo_hinh/04_Random_Forest/rf_v2/train_random_forest.py']})
    write(out/'manifest.json',manifest)
    cv_rows=[];val_rows=[]
    train={};validation={};folds={}
    for service in ['yellow','green']:
        train[service]=load(service,'train');validation[service]=load(service,'validation')
        folds[service]=split.get_cv_indices(train[service][2])
    for name,settings in CONFIGURATIONS.items():
        print('CANDIDATE',name,flush=True)
        for service in ['yellow','green']:
            X,y,keys=train[service];V,vy,vkeys=validation[service]
            for i,(a,b) in enumerate(folds[service],1):
                if not np.array_equal(a,np.arange(len(a))) or b[0]!=a[-1]+1:
                    raise ValueError('CV requires consecutive expanding prefixes')
                t=time.perf_counter();m=ModernRegressor(**settings).fit(X.iloc[a],y.iloc[a])
                pred=m.predict(X.iloc[b]);stats=score(y.iloc[b],pred)
                cv_rows.append(dict(candidate=name,service=service,fold=i,seconds=time.perf_counter()-t,**stats))
                pd.DataFrame(cv_rows).to_csv(out/'cv_results.csv',index=False)
                print(name,service,'CV',i,round(stats['MAE'],6),flush=True)
            t=time.perf_counter();m=ModernRegressor(**settings).fit(X,y)
            pred=m.predict(V);stats=score(vy,pred)
            artifact=out/'models'/f'{service}_{name}.joblib';joblib.dump(m,artifact,compress=3)
            restored=joblib.load(artifact);np.testing.assert_array_equal(restored.predict(V),pred)
            # Predict a shorter prefix to verify no later rows influence earlier forecasts.
            np.testing.assert_allclose(restored.predict(V.iloc[:240]),pred[:240],rtol=1e-11,atol=1e-11)
            tab=ev.make_prediction_table(vkeys,vy,pred,name,'validation','offline_search')
            tab.to_parquet(out/'predictions'/f'{service}_{name}_validation.parquet',index=False)
            baseline=ev.count_mae(vy,V.lag_168)
            cv_mae=float(np.mean([r['MAE'] for r in cv_rows if r['candidate']==name and r['service']==service]))
            val_rows.append(dict(candidate=name,service=service,split='validation',cv_MAE=cv_mae,
                normalized_MAE=stats['MAE']/baseline,fit_predict_seconds=time.perf_counter()-t,
                model_file=artifact.relative_to(out).as_posix(),**stats))
            pd.DataFrame(val_rows).to_csv(out/'validation_results.csv',index=False)
            print('MAY',name,service,round(stats['MAE'],6),flush=True)
    grid=pd.DataFrame(val_rows).groupby('candidate')[['normalized_MAE','cv_MAE']].mean().reset_index()
    selected=grid.sort_values(['normalized_MAE','cv_MAE','candidate']).iloc[0].candidate
    grid.to_csv(out/'joint_selection.csv',index=False)
    selection=dict(candidate=selected,settings=CONFIGURATIONS[selected],selected_on='May only',
                   normalized_MAE=float(grid.loc[grid.candidate.eq(selected),'normalized_MAE'].iloc[0]))
    write(out/'selected_configuration.json',selection)  # Lock before opening June.
    print('LOCKED WINNER',selected,flush=True)
    # Existing RF is an eligible incumbent, judged on the same May split.
    rfbase=ROOT/'Mo_hinh/04_Random_Forest/rf_v2/Ket_qua'
    comparison=[]
    for service in ['yellow','green']:
        X,y,k=train[service];V,vy,vk=validation[service]
        T,ty,tk=load(service,'test')
        model=joblib.load(out/'models'/f'{service}_{selected}.joblib')
        history=pd.concat([V,T],ignore_index=True)
        before=time.perf_counter();pred=model.predict(history)[len(V):]
        inference_seconds=time.perf_counter()-before
        selected_val=next(r for r in val_rows if r['candidate']==selected and r['service']==service)
        comparison.append(dict(service=service,split='validation',model=selected,MAE=selected_val['MAE'],RMSE=selected_val['RMSE'],verification='reproduced'))
        comparison.append(dict(service=service,split='test',model=selected,inference_seconds=inference_seconds,verification='reproduced',**score(ty,pred)))
        ev.make_prediction_table(tk,ty,pred,selected,'test','locked_after_May').to_parquet(out/'predictions'/f'{service}_{selected}_test.parquet',index=False)
        for part,target,frame in [('validation',vy,V),('test',ty,T)]:
            comparison.append(dict(service=service,split=part,model='lag_168',verification='reproduced',**score(target,frame.lag_168)))
        rf_files=list((rfbase/service.capitalize()).glob('*/validation_metrics.json'))
        assert len(rf_files)==1
        r=json.loads(rf_files[0].read_text(encoding='utf-8'))
        comparison.append(dict(service=service,split='validation',model='Random Forest V2',verification='published_verified_checkpoint',MAE=r['MAE'],RMSE=r['RMSE']))
    for r in pd.read_csv(rfbase/'Test_thang_6/metrics.csv').to_dict('records'):
        comparison.append(dict(service=r['service'],split='test',model='Random Forest V2',verification='published_verified_checkpoint',MAE=r['MAE'],RMSE=r['RMSE']))
    comp=pd.DataFrame(comparison);comp.to_csv(out/'comparison.csv',index=False)
    refs=[]
    for service in ['yellow','green']:
        for part in ['validation','test']:
            rows=comp[comp.service.eq(service)&comp.split.eq(part)].set_index('model')
            for ref in ['lag_168','Random Forest V2']:
                refs.append(dict(service=service,split=part,reference=ref,candidate=selected,
                    MAE_reduction_pct=float(100*(1-rows.loc[selected,'MAE']/rows.loc[ref,'MAE'])),
                    RMSE_reduction_pct=float(100*(1-rows.loc[selected,'RMSE']/rows.loc[ref,'RMSE']))))
    pd.DataFrame(refs).to_csv(out/'improvements.csv',index=False)
    # Final recommendation is made by May, even if June ordering differs.
    incumbent=float(np.mean([comp[(comp.service==s)&(comp.split=='validation')&(comp.model=='Random Forest V2')].iloc[0].MAE /
                       comp[(comp.service==s)&(comp.split=='validation')&(comp.model=='lag_168')].iloc[0].MAE for s in ['yellow','green']]))
    recommended=selected if selection['normalized_MAE']<incumbent else 'Random Forest V2'
    manifest.update(status='completed',selected_new_model=selection,recommendation_by_May=recommended,
        incumbent_normalized_MAE=incumbent,finished_utc=datetime.now(timezone.utc).isoformat(),
        production_models_replaced=False)
    write(out/'manifest.json',manifest)
    print(comp[['service','split','model','MAE','RMSE']].to_string(index=False),flush=True)
    print('RECOMMENDATION (MAY):',recommended,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    with threadpool_limits(limits=4):
        import torch
        torch.set_num_threads(4)
        main(args.output)
