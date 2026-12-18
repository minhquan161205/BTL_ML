"""Verify the final R2 package without fitting models or changing files."""
from pathlib import Path
import hashlib
import json
import sys
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=HERE/'Ket_qua_chinh'
STEP5=ROOT/'Chuan_bi_chung/05_Chia_tap_va_tien_xu_ly'
sys.path[:0]=[str(HERE),str(STEP5),str(ROOT/'Chuan_bi_chung/06_Baseline_va_danh_gia')]
from decision_tree_r2 import DecisionTreeR2Regressor,F1
from split_data import load_split,get_cv_indices
from evaluation import score_prediction_table


def main():
    manifest=json.loads((OUT/'final_manifest.json').read_text(encoding='utf8'))
    assert manifest['no_hyperparameter_search'] and not manifest['final_models_refit']
    for name,digest in manifest['source_sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    for name,digest in manifest['artifacts'].items():
        assert hashlib.sha256((OUT/name).read_bytes()).hexdigest()==digest,name
    metrics=pd.read_csv(OUT/'metrics.csv')
    for service in ['yellow','green']:
        data=STEP5/'Ket_qua'/service.capitalize()
        train,ty,tkeys=load_split(data/'01_Train'/f'{service}_train.parquet')
        folds=get_cv_indices(tkeys)
        models={name:joblib.load(OUT/'models'/f'{service}_{name}.joblib') for name in ['r2','original']}
        assert isinstance(models['r2'],DecisionTreeR2Regressor)
        assert models['r2'].expanded_features_==18
        assert list(models['r2'].design(train).columns)==F1
        assert manifest['raw_features']==9 and manifest['derived_features']==0 and manifest['encoded_features']==18
        for name,digest in manifest['final_model_sha256'].items():
            assert hashlib.sha256((OUT/'models'/name).read_bytes()).hexdigest()==digest,name
        for row in metrics[metrics.service.eq(service)].to_dict('records'):
            table=pd.read_parquet(OUT/row['prediction_file'])
            month=int(row['month'])
            if month in [2,3,4]:
                _,b=folds[month-2]
                X=train.iloc[b].reset_index(drop=True);y=ty.iloc[b].reset_index(drop=True);keys=tkeys.iloc[b].reset_index(drop=True)
            elif month in [5,6]:
                tag,folder=('validation','02_Validation') if month==5 else ('test','03_Test')
                X,y,keys=load_split(data/folder/f'{service}_{tag}.parquet')
            else:raise AssertionError('Evaluation outside January-June scope')
            np.testing.assert_array_equal(table.y_true,y)
            stats=score_prediction_table(table,reference_keys=keys)
            for metric in ['MAE','RMSE','mean_error']:
                np.testing.assert_allclose(stats[metric],row[metric],rtol=1e-12,atol=1e-12)
            if row['model']=='lag_168':np.testing.assert_array_equal(table.y_pred,X.lag_168)
            elif month>=5:
                with threadpool_limits(limits=1):pred=models[row['model']].predict(X)
                np.testing.assert_array_equal(table.y_pred,pred)
        # Group scores must aggregate back to each monthly overall score.
        for group in ['zone','hour']:
            grouped=pd.read_csv(OUT/f'stability_by_{group}.csv')
            for row in metrics[metrics.service.eq(service)].to_dict('records'):
                part=grouped[grouped.service.eq(service)&grouped.month.eq(row['month'])&grouped.model.eq(row['model'])]
                assert int(part.n_samples.sum())==int(row['n_samples'])
                np.testing.assert_allclose(np.average(part.MAE,weights=part.n_samples),row['MAE'],rtol=1e-12)
                np.testing.assert_allclose(np.sqrt(np.average(part.RMSE**2,weights=part.n_samples)),row['RMSE'],rtol=1e-12)
    print('PASS final package: frozen models, hashes, prediction truth/keys, metrics and month-zone-hour aggregation; zero fits.')
    assert manifest['scope_months']==[1,2,3,4,5,6]
    assert set(metrics.month)=={2,3,4,5,6}
    print('Scope verified: January-June 2023; June test previously inspected.')


if __name__=='__main__':main()
