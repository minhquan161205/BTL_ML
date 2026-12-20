"""Ridge CV tháng 1–4; gộp điểm alpha/fold và cấu hình, không đọc tháng 5/6."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
from sklearn import __version__ as SKLEARN_VERSION
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STEP5 = ROOT / 'Chuan_bi_chung/05_Chia_tap_va_tien_xu_ly'
STEP6 = ROOT / 'Chuan_bi_chung/06_Baseline_va_danh_gia'
sys.path.insert(0, str(STEP5))
sys.path.insert(0, str(STEP6))
from split_data import load_split, get_cv_indices
from preprocessing import make_model_pipeline
from split_data_v2 import load_split_v2
from preprocessing_v2 import make_model_pipeline_v2
from evaluation import make_scorers, regression_metrics

GROUPS = ['F1', 'F2']
REPRESENTATIONS = ['base', 'interaction']


class RidgeInteractions(TransformerMixin, BaseEstimator):
    """Các tương tác cố định của Ridge; không spline, đa thức hoặc phạt riêng nhóm."""

    def fit(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
            raise ValueError('RidgeInteractions requires pandas output from preprocessing')
        self.keep_cols_ = list(X.columns)
        for name, prefix in [('zone', 'zone_id'), ('hour', 'hour'), ('dow', 'day_of_week')]:
            setattr(self, name+'_cols_', [c for c in X if c.startswith('categorical__'+prefix+'_')])
        for name, column in [('wknd', 'is_weekend'), ('rush', 'is_rush_hour'),
                             ('hol', 'is_holiday'), ('bef_hol', 'is_before_holiday'),
                             ('aft_hol', 'is_after_holiday')]:
            col = 'categorical__'+column+'_1'
            setattr(self, name+'_col_', [col] if col in X else [])
        self.ts_cols_ = ['numeric__'+c for c in ['lag_1', 'lag_2', 'lag_24', 'lag_168',
                                               'rolling_mean_24', 'rolling_std_24'] if 'numeric__'+c in X]
        self.hol_lag_cols_ = ['numeric__'+c for c in ['lag_1', 'lag_24', 'lag_168',
                                                    'rolling_mean_24'] if 'numeric__'+c in X]
        self.rush_lag_cols_ = ['numeric__'+c for c in ['lag_1', 'lag_2', 'lag_24', 'lag_168']
                              if 'numeric__'+c in X]
        self.hol_cyc_cols_ = [c for c in ['numeric__hour_sin', 'numeric__hour_cos'] if c in X]
        self.hour_angles_ = np.array([2*np.pi*int(c.rsplit('_', 1)[-1])/24 for c in self.hour_cols_])
        return self

    def transform(self, X):
        main = X[self.keep_cols_].to_numpy(dtype=np.float64)
        zones = X[self.zone_cols_].to_numpy(dtype=np.float64)
        hours = X[self.hour_cols_].to_numpy(dtype=np.float64)
        dows = X[self.dow_cols_].to_numpy(dtype=np.float64)
        wknd = X[self.wknd_col_].to_numpy(dtype=np.float64) if self.wknd_col_ else None
        blocks = [main]
        if zones.shape[1] and hours.shape[1]:
            zh = (zones[:, :, None]*hours[:, None, :]).reshape(len(X), -1)
            blocks.append(zh)
            if wknd is not None:
                blocks.append(zh*wknd)
        if wknd is not None:
            if hours.shape[1]: blocks.append(hours*wknd)
            if zones.shape[1]: blocks.append(zones*wknd)
        if dows.shape[1] and hours.shape[1]:
            blocks.append((dows[:, :, None]*hours[:, None, :]).reshape(len(X), -1))
        if zones.shape[1] and dows.shape[1]:
            blocks.append((zones[:, :, None]*dows[:, None, :]).reshape(len(X), -1))
        if self.rush_col_ and zones.shape[1]:
            blocks.append(zones*X[self.rush_col_].to_numpy(dtype=np.float64))
        if self.hol_col_:
            hol = X[self.hol_col_].to_numpy(dtype=np.float64)
            if self.hol_lag_cols_:
                lags = X[self.hol_lag_cols_].to_numpy(dtype=np.float64)
                blocks.append(hol*lags)
                for cols in [self.bef_hol_col_, self.aft_hol_col_]:
                    if cols: blocks.append(X[cols].to_numpy(dtype=np.float64)*lags[:, :min(2, lags.shape[1])])
            if self.hol_cyc_cols_:
                blocks.append(hol*X[self.hol_cyc_cols_].to_numpy(dtype=np.float64))
            elif hours.shape[1]:
                cyclic = np.hstack([hours@np.sin(self.hour_angles_)[:, None],
                                    hours@np.cos(self.hour_angles_)[:, None]])
                blocks.append(hol*cyclic)
        if self.rush_col_ and self.rush_lag_cols_:
            blocks.append(X[self.rush_col_].to_numpy(dtype=np.float64)*X[self.rush_lag_cols_].to_numpy(dtype=np.float64))
        if self.ts_cols_:
            ts = X[self.ts_cols_].to_numpy(dtype=np.float64)
            if zones.shape[1]: blocks.append((zones[:, :, None]*ts[:, None, :]).reshape(len(X), -1))
            if hours.shape[1]: blocks.append((hours[:, :, None]*ts[:, None, :]).reshape(len(X), -1))
            if wknd is not None: blocks.append(wknd*ts)
        return np.hstack(blocks)


def make_experiment_pipeline(estimator, feature_group, schema, representation='base'):
    """Giữ preprocessing chung; ghép bộ tương tác độc lập của Ridge."""
    if feature_group not in GROUPS:
        raise ValueError('Unknown feature group')
    if representation not in REPRESENTATIONS:
        raise ValueError('Unknown representation')
    factory = make_model_pipeline if feature_group == 'F1' else make_model_pipeline_v2
    pipeline = factory(estimator, feature_group, 'linear', schema)
    if representation != 'base':
        pipeline.named_steps['preprocess'].set_output(transform='pandas')
        basis = RidgeInteractions()
        pipeline.steps.insert(-1, ('basis', basis))
    return pipeline


def search_alphas(pipeline, X, y, folds, alphas, phase):
    """GridSearchCV clone toàn bộ pipeline, không fit biến đổi trước CV."""
    search = GridSearchCV(pipeline, {'model__alpha': list(alphas)},
                          scoring=make_scorers(), refit=False, cv=folds,
                          n_jobs=1, error_score='raise', return_train_score=False)
    with threadpool_limits(limits=1):
        search.fit(X, y)
    raw = search.cv_results_
    cv = pd.DataFrame(dict(alpha=alphas, search_phase=phase,
                           mean_fit_time=raw['mean_fit_time'],
                           mean_score_time=raw['mean_score_time']))
    for metric in ['MAE', 'RMSE']:
        cv[f'mean_cv_{metric}'] = -raw[f'mean_test_{metric}']
        cv[f'std_cv_{metric}'] = raw[f'std_test_{metric}']
        for n in range(1, len(folds) + 1):
            cv[f'fold_{n}_{metric}'] = -raw[f'split{n - 1}_test_{metric}']
    return cv


def run_case(service, group, representation, settings, smoke=False):
    schema = read_json(schema_path(group))
    X, y, keys = load_data(service, group, 'train')
    folds = get_cv_indices(keys)
    fold_info = [dict(fold=n, train_rows=len(train), cv_rows=len(valid),
                      train_start=str(keys.target_hour.iloc[train].min()), train_end=str(keys.target_hour.iloc[train].max()),
                      cv_start=str(keys.target_hour.iloc[valid].min()), cv_end=str(keys.target_hour.iloc[valid].max()))
                 for n, (train, valid) in enumerate(folds, 1)]
    pipeline = make_experiment_pipeline(Ridge(fit_intercept=True), group, schema, representation)
    alphas = settings['smoke_alphas'] if smoke else settings['alphas']
    factors = [] if smoke else settings['refinement_factors']
    if not alphas or any(not np.isfinite(a) or a <= 0 for a in alphas + factors):
        raise ValueError('Alpha and refinement factors must be finite and positive')
    scores = search_alphas(pipeline, X, y, folds, alphas, 'coarse')
    coarse = scores.iloc[int(np.argmin(scores.mean_cv_MAE.to_numpy()))]
    fine = refined_alphas(coarse.alpha, settings) if not smoke else []
    if fine:
        scores = pd.concat([scores, search_alphas(pipeline, X, y, folds, fine, 'fine')], ignore_index=True)
    scores.insert(0, 'candidate_index', range(len(scores)))
    scores['rank_cv_MAE'] = scores.mean_cv_MAE.rank(method='min').astype(int)
    winner = scores.iloc[int(np.argmin(scores.mean_cv_MAE.to_numpy()))]
    best = dict(best_alpha=float(winner.alpha), params={'model__alpha': float(winner.alpha)},
                mean_cv_MAE=float(winner.mean_cv_MAE), mean_cv_RMSE=float(winner.mean_cv_RMSE))
    config = dict(estimator_params=Ridge(fit_intercept=True).get_params(),
                  raw_features=schema['feature_groups'][group])
    key = f'{service}_{group}_{representation}'
    case = dict(case_id=key, service=service, feature_group=group, representation=representation,
                best=best, configuration=config, cv_folds=fold_info,
                train_rows=len(X), raw_feature_count=X.shape[1])
    long = pd.DataFrame([dict(candidate_index=i, alpha=float(row.alpha), search_phase=row.search_phase,
                             **info, MAE=float(row[f'fold_{info["fold"]}_MAE']),
                             RMSE=float(row[f'fold_{info["fold"]}_RMSE']))
                         for i, row in scores.iterrows() for info in fold_info])
    for table in [scores, long]:
        for name, value in reversed(list(dict(case_id=key, service=service, feature_group=group, representation=representation).items())):
            table.insert(0, name, value)
    print(f'PASS {key}: alpha={winner.alpha:g}; CV MAE={winner.mean_cv_MAE:.6f}', flush=True)
    return case, scores, long


def run_matrix(services, destination, config, smoke=False):
    destination = Path(destination)
    groups, representations = config['feature_groups'], config['representations']
    destination.mkdir(parents=True, exist_ok=False)
    saved = dict(status='running', run_id=datetime.now(timezone.utc).isoformat(),
                 configuration=config, services=list(services), smoke_only=smoke, cases=[])
    meta = dict(format_version=1, scikit_learn_version=SKLEARN_VERSION, cv=saved)
    write_json(destination / 'cau_hinh.json', meta)
    wide, long = [], []
    for group in groups:
        for representation in representations:
            for service in services:
                case, scores, folds = run_case(service, group, representation, config, smoke)
                saved['cases'].append(case)
                wide.append(scores)
                long.append(folds)
    write_tables(destination, {
        'cv.csv': pd.concat(wide, ignore_index=True), 'cv_folds.csv': pd.concat(long, ignore_index=True)})
    saved.update(status='completed', finished_utc=datetime.now(timezone.utc).isoformat())
    write_json(destination / 'cau_hinh.json', meta)
    return [case['best'] for case in saved['cases']]


def run_smoke(services, settings):
    with tempfile.TemporaryDirectory(prefix='ridge_smoke_') as temporary:
        return run_matrix(services, Path(temporary) / 'results', settings, smoke=True)


def main():
    parser = argparse.ArgumentParser(description='Ridge monthly CV; compact output, Jan-Apr only.')
    parser.add_argument('--service', choices=['yellow', 'green', 'both'], default='both')
    parser.add_argument('--feature-group', choices=GROUPS, default='F1')
    parser.add_argument('--representation', choices=REPRESENTATIONS, default='base')
    parser.add_argument('--matrix', action='store_true')
    parser.add_argument('--smoke', action='store_true', help='Temporary output, automatically removed')
    parser.add_argument('--output', help='New result directory; existing results are never overwritten')
    args = parser.parse_args()
    config = read_json(HERE / 'ridge_experiments.json')
    if not args.matrix:
        config.update(feature_groups=[args.feature_group], representations=[args.representation])
    services = ['yellow', 'green'] if args.service == 'both' else [args.service]
    if args.smoke:
        if args.output:
            parser.error('--smoke uses temporary output; omit --output')
        run_smoke(services, config)
    else:
        run_matrix(services, Path(args.output) if args.output else HERE / 'Ket_qua', config)




# Đọc dữ liệu và lưu kết quả.


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def data_directory(feature_group):
    return STEP5 / ('Ket_qua' if feature_group == 'F1' else 'Ket_qua_v2')


def schema_path(group):
    return data_directory(group) / ('feature_schema.json' if group == 'F1' else 'feature_schema_v2.json')


def load_data(service, group, split):
    """Dùng đúng tập của nhóm và kiểm tra tháng; không tự chia lại dữ liệu."""
    part = {'train': '01_Train', 'validation': '02_Validation', 'test': '03_Test'}[split]
    path = data_directory(group) / service.capitalize() / part / f'{service}_{split}.parquet'
    loader = load_split if group == 'F1' else load_split_v2
    X, y, keys = loader(path, group, schema_path=schema_path(group))
    months = {'train': {1, 2, 3, 4}, 'validation': {5}, 'test': {6}}[split]
    if set(keys.service_type) != {service} or set(keys.target_hour.dt.year) != {2023} or set(keys.target_hour.dt.month) != months:
        raise ValueError('Wrong service or time period')
    return X, y, keys


def metrics(y, predictions):
    """MAE/RMSE/bias sau khi chặn dự đoán âm về 0, cùng quy ước chấm chung."""
    values = regression_metrics(y, predictions)
    return {name: values[name] for name in ['MAE', 'RMSE', 'mean_error']}


def refined_alphas(alpha, settings):
    return sorted({float(f'{alpha * v:.12g}') for v in settings['refinement_factors']}
                  - set(settings['alphas']))


def write_tables(folder, tables):
    for name, table in tables.items():
        table.to_csv(Path(folder) / name, index=False, encoding='utf-8-sig')


def load_results(folder, section='cv'):
    """Chỉ đọc cấu hình đã lưu; từ chối bước chạy chưa hoàn tất."""
    meta = read_json(Path(folder) / 'cau_hinh.json')
    if meta[section]['status'] != 'completed' or meta['cv'].get('smoke_only'):
        raise ValueError('Completed non-smoke results are required')
    return meta


if __name__ == '__main__':
    main()
