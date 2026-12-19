"""Ridge CV tháng 1–4; gộp điểm alpha/fold và cấu hình, không đọc tháng 5/6."""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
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
from evaluation import make_scorers

GROUPS = ['F1', 'F2']
REPRESENTATIONS = ['base', 'interaction']
PACKAGES = ['numpy', 'pandas', 'scikit-learn', 'pyarrow', 'scipy', 'joblib', 'threadpoolctl']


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


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def source_digest(path):
    """Hash mã Python theo LF; hash dữ liệu/artifact vẫn dùng digest byte nguyên gốc."""
    return hashlib.sha256(Path(path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def artifact_path(folder, name):
    path = (Path(folder) / name).resolve()
    if Path(name).is_absolute() or not path.is_relative_to(Path(folder).resolve()):
        raise ValueError('Artifact path must stay inside the result folder')
    return path


def check_artifacts(folder, hashes, expected):
    if set(hashes) != set(expected) or any(digest(artifact_path(folder, name)) != value for name, value in hashes.items()):
        raise ValueError('Missing or modified result artifacts')


def data_directory(feature_group):
    return STEP5 / ('Ket_qua' if feature_group == 'F1' else 'Ket_qua_v2')


def input_hashes(service, group, validation=False):
    data = data_directory(group)
    names = [f'{service.capitalize()}/01_Train/{service}_train.parquet',
             'feature_schema.json' if group == 'F1' else 'feature_schema_v2.json']
    if validation:
        names.append(f'{service.capitalize()}/02_Validation/{service}_validation.parquet')
    return {name: digest(data / name) for name in names}


def runtime_hashes():
    names = ['Mo_hinh/02_Ridge_Regression/train_ridge_experiments.py',
             'Chuan_bi_chung/05_Chia_tap_va_tien_xu_ly/split_data.py',
             'Chuan_bi_chung/05_Chia_tap_va_tien_xu_ly/preprocessing.py',
             'Chuan_bi_chung/05_Chia_tap_va_tien_xu_ly/split_data_v2.py',
             'Chuan_bi_chung/05_Chia_tap_va_tien_xu_ly/preprocessing_v2.py',
             'Chuan_bi_chung/06_Baseline_va_danh_gia/evaluation.py']
    return {name: source_digest(ROOT / name) for name in names}


def factory_digest():
    tree = ast.parse(Path(__file__).read_text(encoding='utf-8'))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'make_experiment_pipeline')
    return hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()


def case_id(service, group, representation):
    return f'{service}_{group}_{representation}'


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



def load_results(folder):
    """Đọc CV đã hoàn tất; kiểm tra hash, điểm hai bảng và cấu hình từng case."""
    folder = Path(folder)
    meta = read_json(folder / 'cau_hinh.json')
    saved = meta['cv']
    if meta.get('format_version') != 1 or saved.get('status') != 'completed' or saved.get('smoke_only') is not False:
        raise ValueError('Completed non-smoke compact CV results are required')
    if saved['runtime_sha256'] != runtime_hashes() or saved['factory_sha256'] != factory_digest():
        raise ValueError('Training code differs from the recorded compact CV implementation')
    check_artifacts(folder, saved['artifact_sha256'], ['cv.csv', 'cv_folds.csv'])
    wide, long = (pd.read_csv(folder / name) for name in ['cv.csv', 'cv_folds.csv'])
    settings = saved['configuration']
    expected = {case_id(s, g, r) for g in settings['feature_groups']
                for r in settings['representations'] for s in saved['services']}
    cases = saved['cases']
    if (not expected or len(cases) != len(expected) or {c['case_id'] for c in cases} != expected
            or set(wide.case_id) != expected or set(long.case_id) != expected
            or wide.duplicated(['case_id', 'candidate_index']).any()
            or long.duplicated(['case_id', 'candidate_index', 'fold']).any()):
        raise ValueError('Incomplete or duplicate CV case matrix')
    for case in cases:
        service, group, representation = (case[k] for k in ['service', 'feature_group', 'representation'])
        key, config, best = case['case_id'], case['configuration'], case['best']
        schema = read_json(data_directory(group) / ('feature_schema.json' if group == 'F1' else 'feature_schema_v2.json'))
        basis = make_experiment_pipeline(Ridge(), group, schema, representation).named_steps.get('basis')
        if (config['feature_group'] != group or config['representation'] != representation
                or config['raw_features'] != schema['feature_groups'][group]
                or case['raw_feature_count'] != len(config['raw_features'])
                or json.dumps(config['basis_params'], sort_keys=True) != json.dumps(basis.get_params() if basis else None, sort_keys=True)):
            raise ValueError('CV raw features or basis configuration differs from the factory')
        scores = wide[wide.case_id == key].reset_index(drop=True)
        folds = long[long.case_id == key].sort_values(['candidate_index', 'fold']).reset_index(drop=True)
        coarse = scores[scores.search_phase.isin(['coarse', 'coarse_reused'])]
        fine = scores[scores.search_phase == 'fine']
        if (coarse.empty or len(coarse) + len(fine) != len(scores)
                or config['coarse_alphas'] != settings['alphas']
                or coarse.alpha.tolist() != config['coarse_alphas']
                or fine.alpha.tolist() != config['fine_alphas']
                or config['refinement_factors'] != settings['refinement_factors']):
            raise ValueError('Coarse/fine alpha settings disagree with CV tables')
        coarse_alpha = coarse.iloc[int(np.argmin(coarse.mean_cv_MAE.to_numpy()))].alpha
        expected_fine = sorted({float(f'{coarse_alpha * v:.12g}') for v in settings['refinement_factors']}
                               - set(settings['alphas']))
        if config['fine_alphas'] != expected_fine:
            raise ValueError('Fine alpha grid disagrees with the coarse winner')
        fold_fields = {'fold', 'train_rows', 'cv_rows', 'train_start', 'train_end', 'cv_start', 'cv_end'}
        if any(set(info) != fold_fields for info in case['cv_folds']):
            raise ValueError('Incomplete fold boundaries or row counts')
        if (key != case_id(service, group, representation) or group not in GROUPS
                or representation not in REPRESENTATIONS or service not in ['yellow', 'green']
                or config['estimator_params'] != Ridge(fit_intercept=True).get_params()
                or config.get('estimator_class') != 'Ridge' or config.get('target_transform') != 'identity'
                or config.get('irls_iterations') != 0
                or config['searched_grid']['model__alpha'] != scores.alpha.tolist()
                or scores.candidate_index.tolist() != list(range(len(scores)))
                or scores.alpha.duplicated().any() or len(case['cv_folds']) != 3
                or case['source_sha256'] != input_hashes(service, group)):
            raise ValueError('CV data or effective configuration mismatch')
        numeric = scores.filter(regex=r'(^alpha$|_cv_|^fold_)').select_dtypes(include='number')
        if not np.isfinite(numeric.to_numpy()).all() or (numeric < 0).any().any() or (scores.alpha <= 0).any():
            raise ValueError('Invalid CV scores or alpha')
        for table in [scores, folds]:
            for col, value in [('service', service), ('feature_group', group), ('representation', representation)]:
                if not table[col].eq(value).all():
                    raise ValueError('Cross-case CV table identity mismatch')
        if len(folds) != len(scores) * 3:
            raise ValueError('Incomplete fold table')
        for metric in ['MAE', 'RMSE']:
            values = scores[[f'fold_{n}_{metric}' for n in [1, 2, 3]]].to_numpy()
            if (not np.allclose(values.mean(axis=1), scores[f'mean_cv_{metric}'], rtol=1e-12)
                    or not np.allclose(values.std(axis=1), scores[f'std_cv_{metric}'], rtol=1e-12)
                    or not np.allclose(values.ravel(), folds[metric], rtol=1e-12)):
                raise ValueError('Wide/long fold scores disagree')
        for i, row in scores.iterrows():
            actual = folds[folds.candidate_index == i]
            if (actual.fold.tolist() != [1, 2, 3] or not actual.alpha.eq(row.alpha).all()
                    or not actual.search_phase.eq(row.search_phase).all()):
                raise ValueError('Fold candidate identity mismatch')
            for info, (_, item) in zip(case['cv_folds'], actual.iterrows()):
                if any(item[k] != v for k, v in info.items()):
                    raise ValueError('Fold time boundaries or row counts disagree')
        index = int(np.argmin(scores.mean_cv_MAE.to_numpy()))
        winner = scores.iloc[index]
        if (best['candidate_index'] != index or best['params'] != {'model__alpha': float(winner.alpha)}
                or best['n_candidates'] != len(scores) or best['n_folds'] != 3
                or any(best[k] != case[k] for k in ['service', 'feature_group', 'representation'])):
            raise ValueError('CV best candidate metadata mismatch')
        for key in ['best_alpha', 'mean_cv_MAE', 'mean_cv_RMSE', 'std_cv_MAE', 'std_cv_RMSE']:
            value = winner.alpha if key == 'best_alpha' else winner[key]
            if not np.isclose(best[key], value, rtol=1e-12, atol=1e-12):
                raise ValueError('CV best scores disagree')
        if config['packages'] != {name: version(name) for name in PACKAGES}:
            raise ValueError('Library versions changed since CV')
    return meta, wide, long


def run_case(service, group, representation, settings, smoke=False):
    data = data_directory(group)
    schema_path = data / ('feature_schema.json' if group == 'F1' else 'feature_schema_v2.json')
    before, code = input_hashes(service, group), runtime_hashes()
    schema = read_json(schema_path)
    loader = load_split if group == 'F1' else load_split_v2
    X, y, keys = loader(data / service.capitalize() / '01_Train' / f'{service}_train.parquet',
                        group, schema_path=schema_path)
    if set(keys.service_type) != {service}:
        raise ValueError('Wrong training service')
    folds = get_cv_indices(keys)
    fold_info = [dict(fold=n, train_rows=len(train), cv_rows=len(valid),
                      train_start=str(keys.target_hour.iloc[train].min()), train_end=str(keys.target_hour.iloc[train].max()),
                      cv_start=str(keys.target_hour.iloc[valid].min()), cv_end=str(keys.target_hour.iloc[valid].max()))
                 for n, (train, valid) in enumerate(folds, 1)]
    pipeline = make_experiment_pipeline(Ridge(fit_intercept=True), group, schema, representation)
    alphas = settings['smoke_alphas'] if smoke else settings['alphas']
    factors = [] if smoke else settings['refinement_factors']
    for values in [alphas, factors]:
        if any(isinstance(v, bool) or not np.isfinite(v) or v <= 0 for v in values):
            raise ValueError('Alpha and refinement factors must be finite and positive')
    if not alphas or len(set(alphas)) != len(alphas):
        raise ValueError('Alpha grid must be nonempty and unique')
    scores = search_alphas(pipeline, X, y, folds, alphas, 'coarse')
    coarse = scores.iloc[int(np.argmin(scores.mean_cv_MAE.to_numpy()))]
    fine = sorted({float(f'{coarse.alpha * v:.12g}') for v in factors} - set(alphas))
    if fine:
        scores = pd.concat([scores, search_alphas(pipeline, X, y, folds, fine, 'fine')], ignore_index=True)
    scores.insert(0, 'candidate_index', range(len(scores)))
    scores['rank_cv_MAE'] = scores.mean_cv_MAE.rank(method='min').astype(int)
    index = int(np.argmin(scores.mean_cv_MAE.to_numpy()))
    winner = scores.iloc[index]
    best = dict(service=service, feature_group=group, representation=representation,
                best_alpha=float(winner.alpha), params={'model__alpha': float(winner.alpha)}, candidate_index=index,
                mean_cv_MAE=float(winner.mean_cv_MAE), std_cv_MAE=float(winner.std_cv_MAE),
                mean_cv_RMSE=float(winner.mean_cv_RMSE), std_cv_RMSE=float(winner.std_cv_RMSE),
                coarse_best_alpha=float(coarse.alpha), coarse_mean_cv_MAE=float(coarse.mean_cv_MAE),
                alpha_refinement_MAE_gain=float(coarse.mean_cv_MAE - winner.mean_cv_MAE),
                n_candidates=len(scores), n_folds=len(folds), n_cv_fits=len(scores) * len(folds),
                n_reused_cv_fits=0, alpha_at_grid_boundary=float(winner.alpha) in [float(scores.alpha.min()), float(scores.alpha.max())])
    config = dict(feature_group=group, representation=representation, estimator_class='Ridge',
                  estimator_params=Ridge(fit_intercept=True).get_params(), target='pickup_count',
                  target_transform='identity', irls_iterations=0, raw_features=schema['feature_groups'][group],
                  weather_assumption=schema.get('weather_note') if group == 'F2' else None,
                  basis_params=pipeline.named_steps['basis'].get_params() if representation != 'base' else None,
                  searched_grid={'model__alpha': scores.alpha.tolist()}, coarse_alphas=list(alphas), fine_alphas=fine,
                  refinement_factors=list(factors),
                  scoring='shared MAE/RMSE; clip at zero; no rounding',
                  selection='lowest unweighted mean CV MAE; ties follow grid order',
                  packages={name: version(name) for name in PACKAGES})
    key = case_id(service, group, representation)
    case = dict(case_id=key, service=service, feature_group=group, representation=representation,
                best=best, configuration=config, source_sha256=before, cv_folds=fold_info,
                train_rows=len(X), raw_feature_count=X.shape[1])
    long = pd.DataFrame([dict(candidate_index=i, alpha=float(row.alpha), search_phase=row.search_phase,
                             **info, MAE=float(row[f'fold_{info["fold"]}_MAE']),
                             RMSE=float(row[f'fold_{info["fold"]}_RMSE']))
                         for i, row in scores.iterrows() for info in fold_info])
    for table in [scores, long]:
        for name, value in reversed(list(dict(case_id=key, service=service, feature_group=group, representation=representation).items())):
            table.insert(0, name, value)
    if before != input_hashes(service, group) or code != runtime_hashes():
        raise ValueError('Training inputs or code changed during CV')
    print(f'PASS {key}: alpha={winner.alpha:g}; CV MAE={winner.mean_cv_MAE:.6f}', flush=True)
    return case, scores, long


def run_matrix(services, destination, config, smoke=False):
    destination = Path(destination)
    groups, representations = config['feature_groups'], config['representations']
    for values, allowed in [(services, ['yellow', 'green']), (groups, GROUPS), (representations, REPRESENTATIONS)]:
        if not values or len(values) != len(set(values)) or not set(values).issubset(allowed):
            raise ValueError('Unsupported or duplicate service/group/representation')
    destination.mkdir(parents=True, exist_ok=False)
    meta = dict(format_version=1, cv=dict(status='running', run_id=datetime.now(timezone.utc).isoformat(),
                configuration=config, services=list(services), smoke_only=smoke, cases=[],
                factory_sha256=factory_digest(), runtime_sha256=runtime_hashes(), artifact_sha256={}))
    wide, long = [], []
    group = representation = service = None
    try:
        write_json(destination / 'cau_hinh.json', meta)
        for group in groups:
            for representation in representations:
                for service in services:
                    case, scores, folds = run_case(service, group, representation, config, smoke)
                    meta['cv']['cases'].append(case)
                    wide.append(scores)
                    long.append(folds)
                    for name, tables in [('cv.csv', wide), ('cv_folds.csv', long)]:
                        pd.concat(tables, ignore_index=True).to_csv(destination / name, index=False, encoding='utf-8-sig')
                        meta['cv']['artifact_sha256'][name] = digest(destination / name)
                    write_json(destination / 'cau_hinh.json', meta)
        if meta['cv']['runtime_sha256'] != runtime_hashes() or any(
                case['source_sha256'] != input_hashes(case['service'], case['feature_group']) for case in meta['cv']['cases']):
            raise ValueError('CV inputs or code changed before completion')
        meta['cv']['status'] = 'completed'
        return [case['best'] for case in meta['cv']['cases']]
    except BaseException as exc:
        meta['cv'].update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                          failed_case=[group, representation, service], error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        meta['cv']['finished_utc'] = datetime.now(timezone.utc).isoformat()
        write_json(destination / 'cau_hinh.json', meta)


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
    config.pop('results_dir', None)
    services = ['yellow', 'green'] if args.service == 'both' else [args.service]
    if args.smoke:
        if args.output:
            parser.error('--smoke uses temporary output; omit --output')
        run_smoke(services, config)
    else:
        run_matrix(services, Path(args.output) if args.output else HERE / 'Ket_qua', config)


if __name__ == '__main__':
    main()
