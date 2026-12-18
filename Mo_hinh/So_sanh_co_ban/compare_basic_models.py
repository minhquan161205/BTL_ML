"""Compare four basic regressors on original F1 and May validation only.

OLS: ordinary least squares. Ridge: fixed F1/base alphas previously selected by
CV (Yellow 30, Green 150). Tree: existing original CART checkpoints. Forest:
original V1 grid, selected by Jan-Apr temporal CV on F1 for BOTH services.
No engineered interactions, transformed targets, residual baseline or leaf
shrinkage. Does not modify any member's production models or open June test.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import sys
import time
import runpy

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / 'Ket_qua'
STEP5 = ROOT / 'Chuan_bi_chung/05_Chia_tap_va_tien_xu_ly'
TREE = ROOT / 'Mo_hinh/03_Decision_Tree/Ket_qua_chinh'
sys.path[:0] = [str(STEP5), str(ROOT/'Chuan_bi_chung/06_Baseline_va_danh_gia')]
from split_data import load_split, get_cv_indices
from preprocessing import make_model_pipeline
from evaluation import make_scorers, make_prediction_table, score_prediction_table

NAMES = ['Linear Regression', 'Ridge', 'Decision Tree', 'Random Forest']
COLORS = ['#52738D', '#8870A6', '#087F75', '#B38132']


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
        allow_nan=False, default=lambda v: v.item() if isinstance(v, np.generic) else str(v)), encoding='utf8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plot-only', action='store_true')
    args = p.parse_args()
    if args.plot_only:
        verify()
        plot(pd.read_csv(OUT/'comparison.csv'))
        seal()
        return
    # Existing experiment results are never silently overwritten.
    OUT.mkdir(parents=True, exist_ok=False)
    (OUT/'predictions').mkdir()
    forest_config = runpy.run_path(str(ROOT/'Mo_hinh/04_Random_Forest/train_random_forest.py'))
    protocol = dict(status='running', started_utc=datetime.now(timezone.utc).isoformat(),
        split='May validation', train='Jan-Apr only', feature_group='F1', raw_features=9,
        preprocessing='shared one-hot calendar/zone, numeric scaling for linear models only',
        primary_metric='MAE', basic_means='original algorithms with standard parameter selection; not all library defaults',
        no_extensions=['interactions', 'extra features', 'target transform', 'residual correction', 'leaf shrinkage'],
        test_opened=False, selected_ridge_alpha={'yellow':30., 'green':150.},
        ridge_alpha_source='Mo_hinh/02_Ridge_Regression/KET_QUA_THUC_NGHIEM.md, F1/base CV table',
        forest_grid=forest_config['PARAM_GRID'], forest_selection='lowest mean Jan-Apr temporal CV MAE on F1',
        tree_source='original CART checkpoints preserved alongside R2; fixed previous CV-selected parameters',
        source_sha256={}, results=[])
    sources = [Path(__file__), ROOT/'Mo_hinh/04_Random_Forest/train_random_forest.py',
        ROOT/'Mo_hinh/02_Ridge_Regression/KET_QUA_THUC_NGHIEM.md', STEP5/'preprocessing.py',
        STEP5/'split_data.py', STEP5/'Ket_qua/feature_schema.json',
        ROOT/'Chuan_bi_chung/06_Baseline_va_danh_gia/evaluation.py']
    sources += list((TREE/'models').glob('*_original.joblib'))
    for service in ['yellow', 'green']:
        d=STEP5/'Ket_qua'/service.capitalize()
        sources += [d/'01_Train'/f'{service}_train.parquet', d/'02_Validation'/f'{service}_validation.parquet']
    protocol['source_sha256'] = {str(s.relative_to(ROOT)): digest(s) for s in sources}
    save_json(OUT/'protocol.json', protocol)
    rows = []
    try:
        with threadpool_limits(limits=1):
            for service in ['yellow', 'green']:
                d=STEP5/'Ket_qua'/service.capitalize()
                X,y,k=load_split(d/'01_Train'/f'{service}_train.parquet')
                folds=get_cv_indices(k)
                # RF's V1 grid uses only original RandomForestRegressor on F1.
                rf=make_model_pipeline(RandomForestRegressor(random_state=42,n_jobs=4),family='tree')
                search=GridSearchCV(rf,protocol['forest_grid'],cv=folds,scoring=make_scorers(),
                    refit='MAE',n_jobs=1,error_score='raise')
                print('CV Random Forest V1 F1:',service,flush=True)
                started=time.perf_counter();search.fit(X,y);rf_seconds=time.perf_counter()-started
                cv=pd.DataFrame(search.cv_results_)
                cv['mean_cv_MAE']=-cv.mean_test_MAE;cv['mean_cv_RMSE']=-cv.mean_test_RMSE
                cv.to_csv(OUT/f'{service}_forest_cv.csv',index=False)
                search.best_estimator_.named_steps['model'].n_jobs=1
                V,vy,vk=load_split(d/'02_Validation'/f'{service}_validation.parquet')
                assert len(X)==27110 and len(V)==7440 and vk.target_hour.dt.month.eq(5).all()
                models={
                    'Linear Regression':make_model_pipeline(LinearRegression(),family='linear'),
                    'Ridge':make_model_pipeline(Ridge(alpha=protocol['selected_ridge_alpha'][service]),family='linear'),
                    'Decision Tree':joblib.load(TREE/'models'/f'{service}_original.joblib'),
                    'Random Forest':search.best_estimator_}
                baseline=score_prediction_table(make_prediction_table(vk,vy,V.lag_168,'lag_168','validation'),reference_keys=vk)
                for name,model in models.items():
                    if name in ['Linear Regression','Ridge']:
                        model.fit(X,y)
                    assert list(model.feature_names_in_)==list(X.columns)
                    pred=model.predict(V)
                    table=make_prediction_table(vk,vy,pred,name,'validation','basic_four_F1')
                    metric=score_prediction_table(table,reference_keys=vk)
                    file=f'predictions/{service}_{name.lower().replace(" ","_")}.parquet'
                    table.to_parquet(OUT/file,index=False)
                    params=model.named_steps['model'].get_params()
                    row=dict(service=service,model=name,split='validation',feature_group='F1',
                        train_rows=len(X),validation_rows=len(V),prediction_file=file,
                        baseline_MAE=baseline['MAE'],baseline_RMSE=baseline['RMSE'],**metric)
                    rows.append(row)
                    protocol['results'].append(dict(service=service,model=name,params=params,
                        rf_best_cv_MAE=float(-search.best_score_) if name=='Random Forest' else None,
                        rf_cv_and_refit_seconds=rf_seconds if name=='Random Forest' else None,**metric))
                    pd.DataFrame(rows).to_csv(OUT/'comparison.csv',index=False)
                    save_json(OUT/'protocol.json',protocol)
                    print('BASIC',service,name,f'MAE={metric["MAE"]:.6f}',f'RMSE={metric["RMSE"]:.6f}',flush=True)
        protocol['status']='completed'
        save_json(OUT/'protocol.json',protocol)
        plot(pd.DataFrame(rows))
        seal()
        verify()
    except BaseException as error:
        protocol.update(status='failed',error=repr(error));save_json(OUT/'protocol.json',protocol)
        raise


def plot(frame):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'svg.fonttype':'none'})
    fig,axes=plt.subplots(2,2,figsize=(14,8),layout='constrained')
    fig.suptitle('Bốn thuật toán cơ bản · cùng F1 · validation tháng 5/2023',fontsize=17,weight='bold')
    for i,service in enumerate(['yellow','green']):
        part=frame[frame.service.eq(service)].set_index('model')
        for j,metric in enumerate(['MAE','RMSE']):
            ax=axes[i,j];values=[part.loc[n,metric] for n in NAMES]
            base=float(part.iloc[0]['baseline_'+metric])
            bars=ax.bar(['Linear\nOLS','Ridge','Decision\nTree','Random\nForest'],values,color=COLORS,width=.64)
            ax.bar_label(bars,fmt='%.4f',padding=4,fontsize=10)
            ax.axhline(base,color='#7C858D',lw=1.2,ls='--',label=f'Baseline lag 168: {base:.3f}')
            ax.set(title=f'{service.title()} · {metric}',ylabel='Lượt đón / mẫu vùng–giờ',ylim=(0,max(base,max(values))*1.2))
            ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
            ax.legend(frameon=False,fontsize=9,loc='upper right')
    for ext in ['png','svg']:
        fig.savefig(OUT/f'so_sanh_4_mo_hinh_co_ban.{ext}',dpi=180,bbox_inches='tight',facecolor='white')
    plt.close(fig)
    payload=dict(scope='Same original F1; Jan-Apr training; May validation; basic algorithms with parameter selection',
        unit='pickups per zone-hour',lower_is_better=True,results=frame.to_dict('records'))
    save_json(OUT/'comparison.json',payload)


def seal():
    protocol=json.loads((OUT/'protocol.json').read_text(encoding='utf8'))
    for name,sha in protocol['source_sha256'].items():assert digest(ROOT/name)==sha,name
    save_json(OUT/'manifest.json',dict(source_sha256=protocol['source_sha256'],
        artifacts={str(p.relative_to(OUT)):digest(p) for p in OUT.rglob('*') if p.is_file() and p.name!='manifest.json'}))


def verify():
    manifest=json.loads((OUT/'manifest.json').read_text(encoding='utf8'))
    for name,sha in manifest['source_sha256'].items():assert digest(ROOT/name)==sha,name
    for name,sha in manifest['artifacts'].items():assert digest(OUT/name)==sha,name
    frame=pd.read_csv(OUT/'comparison.csv');assert len(frame)==8
    assert set(frame.model)==set(NAMES)
    for service in ['yellow','green']:
        d=STEP5/'Ket_qua'/service.capitalize();V,y,k=load_split(d/'02_Validation'/f'{service}_validation.parquet')
        for row in frame[frame.service.eq(service)].to_dict('records'):
            t=pd.read_parquet(OUT/row['prediction_file']);np.testing.assert_array_equal(t.y_true,y)
            score=score_prediction_table(t,reference_keys=k)
            for field in ['MAE','RMSE']:np.testing.assert_allclose(score[field],row[field],rtol=1e-12)
    print('PASS four basic models: same F1, same May keys/labels, metrics and artifact/source hashes.')


if __name__=='__main__':main()
