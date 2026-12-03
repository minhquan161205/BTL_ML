"""Huấn luyện chính thức Linear Basis V3 trên dữ liệu đặc trưng V2 (Ket_qua_v2).

Đọc từ Chuan_bi_chung/05_Chia_tap_va_tien_xu_ly/Ket_qua_v2/, lưu kết quả tách biệt
vào Mo_hinh/01_Linear_Regression/Ket_qua_v3/ (không ghi đè V1 hoặc V2+).
Tuyệt đối không mở tập Test tháng 6 trong quá trình phát triển và lựa chọn mô hình.

Chạy từ thư mục dự án:
    python Mo_hinh/01_Linear_Regression/train_linear_v3.py --service both --feature-group F2
"""
from datetime import datetime, timezone
import argparse
import hashlib
from importlib.metadata import version
import json
import logging
from pathlib import Path
import shutil
import sys
import uuid

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

if not hasattr(hashlib, 'file_digest'):
    def _compat_file_digest(fileobj, digest, /):
        h = hashlib.new(digest) if isinstance(digest, str) else digest()
        while chunk := fileobj.read(65536):
            h.update(chunk)
        return h
    hashlib.file_digest = _compat_file_digest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SHARED = ROOT / 'Chuan_bi_chung'

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SHARED / '05_Chia_tap_va_tien_xu_ly'))
sys.path.insert(0, str(SHARED / '06_Baseline_va_danh_gia'))

from linear_basis_v3 import AdaptiveLinearRegressorV3
from split_data_v2 import load_split_v2, get_cv_indices
from preprocessing_v2 import make_preprocessor_v2
from evaluation import make_scorers, make_prediction_table, score_prediction_table


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def setup_logger(is_smoke):
    logger = logging.getLogger('linear_regression_v3')
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter('%(asctime)s | %(levelname)s | %(message)s')
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if not is_smoke:
        log_dir = HERE / 'Logs'
        log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        log_path = log_dir / f'train_linear_v3_{stamp}.log'
        fh = logging.FileHandler(log_path, encoding='utf-8')
        fh.setFormatter(fmt)
        logger.addHandler(fh)
        logger.info('Bat dau phien train V3. Log luu tai: %s', log_path)
        return log_path
    return None


# Lưới tham số có cơ sở từ Giai đoạn C–F (Exp 0–7):
# - Giữ một ứng viên tương đương V2+ trong lưới để đối chiếu công bằng ngay trên CV.
# - Các ứng viên V3 thử nghiệm poly_core_deg (0 vs 3), Group Ridge (0.5/2/5 vs 1/5/15) và Pseudo-Huber IRLS.
PARAM_GRID_V3 = [
    # 0. V2+ reference inside grid (unregularized OLS, knots=6, no poly3, no zone_spline)
    {
        'model__n_knots': [6],
        'model__poly_core_deg': [0],
        'model__zone_spline_cols': [()],
        'model__alpha_main': [0.0],
        'model__alpha_int': [0.0],
        'model__alpha_zone_nl': [0.0],
        'model__target_power': [0.6],
        'model__irls_mode': ['none'],
        'model__irls_steps': [0],
    },
    # 1. V3 Group Ridge + zone x Spline(lag_1) + Pseudo-Huber IRLS (no poly3 vs poly3)
    {
        'model__n_knots': [4],
        'model__poly_core_deg': [0, 3],
        'model__zone_spline_cols': [('lag_1',)],
        'model__zone_spline_knots': [5],
        'model__alpha_main': [0.5],
        'model__alpha_int': [2.0],
        'model__alpha_zone_nl': [5.0],
        'model__target_power': [0.6],
        'model__irls_mode': ['pseudo_huber'],
        'model__irls_steps': [3],
        'model__huber_delta': [0.75, 1.0],
    },
    # 2. Stronger group regularization (suitable for smaller/noisier counts like Green)
    {
        'model__n_knots': [4],
        'model__poly_core_deg': [0, 3],
        'model__zone_spline_cols': [('lag_1',)],
        'model__zone_spline_knots': [5],
        'model__alpha_main': [1.0],
        'model__alpha_int': [5.0],
        'model__alpha_zone_nl': [15.0],
        'model__target_power': [0.6],
        'model__irls_mode': ['pseudo_huber'],
        'model__irls_steps': [3],
        'model__huber_delta': [0.5, 0.75],
    },
]

SMOKE_GRID_V3 = {
    'model__n_knots': [4],
    'model__poly_core_deg': [0],
    'model__zone_spline_cols': [('lag_1',)],
    'model__alpha_main': [0.5],
    'model__alpha_int': [2.0],
    'model__alpha_zone_nl': [5.0],
    'model__target_power': [0.6],
    'model__irls_mode': ['none'],
    'model__irls_steps': [0],
}


def run_train_v3(services, feature_group, is_smoke):
    data_v2 = SHARED / '05_Chia_tap_va_tien_xu_ly/Ket_qua_v2'
    schema = json.loads((data_v2 / 'feature_schema_v2.json').read_text(encoding='utf-8'))
    baseline_path = SHARED / '06_Baseline_va_danh_gia/Ket_qua/selected_baseline.json'
    baseline_hash = digest(baseline_path)
    baseline = json.loads(baseline_path.read_text(encoding='utf-8'))

    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:8]
    mode_dir = 'Thu_chay_v3' if is_smoke else 'Ket_qua_v3'
    grid = SMOKE_GRID_V3 if is_smoke else PARAM_GRID_V3

    for service in services:
        train_path = data_v2 / service.capitalize() / '01_Train' / f'{service}_train.parquet'
        val_path = data_v2 / service.capitalize() / '02_Validation' / f'{service}_validation.parquet'
        destination = HERE / mode_dir / service.capitalize() / run_id
        destination.mkdir(parents=True, exist_ok=False)
        receipt = {
            'version': 'v3',
            'status': 'running',
            'run_id': run_id,
            'model_name': 'linear_regression_v3',
            'service': service,
            'smoke_only': is_smoke,
            'feature_group': feature_group,
            'test_evaluated': False,
        }
        write_json(destination / 'run_manifest.json', receipt)
        try:
            snapshot = destination / 'Ma_nguon_lan_chay'
            snapshot.mkdir()
            code_paths = [
                Path(__file__).resolve(),
                HERE / 'linear_basis_v3.py',
                HERE / 'linear_basis_v2.py',
                SHARED / '05_Chia_tap_va_tien_xu_ly/split_data_v2.py',
                SHARED / '05_Chia_tap_va_tien_xu_ly/preprocessing_v2.py',
                SHARED / '06_Baseline_va_danh_gia/evaluation.py',
            ]
            for p in code_paths:
                shutil.copy2(p, snapshot / p.name)

            est = AdaptiveLinearRegressorV3()
            config = {
                'version': 'v3',
                'model_name': 'linear_regression_v3',
                'family': 'linear',
                'feature_group': feature_group,
                'estimator_class': type(est).__name__,
                'estimator_params': {k: list(v) if isinstance(v, tuple) else v for k, v in est.get_params().items()},
                'searched_grid': grid,
                'python': sys.version,
                'packages': {p: version(p) for p in ['numpy', 'pandas', 'scikit-learn', 'pyarrow', 'joblib', 'scipy']},
                'code_sha256': {str(p.relative_to(ROOT)): digest(p) for p in code_paths},
            }
            write_json(destination / 'run_configuration.json', config)

            X, y, keys = load_split_v2(train_path, feature_group)
            V, vy, vkeys = load_split_v2(val_path, feature_group)
            frame = pd.read_parquet(train_path)
            folds = get_cv_indices(frame)

            prep = make_preprocessor_v2(feature_group, 'linear', schema)
            prep.set_output(transform='pandas')
            pipeline = Pipeline([('preprocess', prep), ('model', est)])

            search = GridSearchCV(
                pipeline,
                grid,
                scoring=make_scorers(),
                refit='MAE',
                cv=folds,
                n_jobs=1,
                error_score='raise',
                return_train_score=False,
            )
            search.fit(X, y)

            cv = pd.DataFrame(search.cv_results_)
            for metric in ['MAE', 'RMSE']:
                cv[f'mean_cv_{metric}'] = -cv[f'mean_test_{metric}']
                cv[f'std_cv_{metric}'] = cv[f'std_test_{metric}']
            cv.to_csv(destination / 'cv_results.csv', index=False)

            best_p_clean = {k: (list(v) if isinstance(v, tuple) else v) for k, v in search.best_params_.items()}
            write_json(destination / 'best_params.json', {
                'params': best_p_clean,
                'criterion': 'lowest mean CV MAE; ties follow grid order',
                'best_cv_MAE': float(-search.best_score_),
                'n_candidates': len(cv),
                'n_folds': len(folds),
            })

            predicted = search.predict(V)
            table = make_prediction_table(vkeys, vy, predicted, 'linear_regression_v3', 'validation', run_id)
            metrics = score_prediction_table(table, reference_keys=pd.read_parquet(val_path))
            table.to_parquet(destination / 'validation_predictions.parquet', index=False)
            write_json(destination / 'validation_metrics.json', metrics)

            reference = baseline['services'][service]
            write_json(destination / 'baseline_comparison.json', {
                'baseline': reference,
                'model_validation': metrics,
                'MAE_difference': metrics['MAE'] - reference['validation_MAE'],
                'interpretation': 'negative MAE_difference means lower validation error than baseline',
            })

            artifact = destination / 'pipeline.joblib'
            joblib.dump(search.best_estimator_, artifact)
            np.testing.assert_allclose(joblib.load(artifact).predict(V), predicted, rtol=0, atol=0)

            before = {str(p.relative_to(ROOT)): digest(p) for p in [train_path, val_path, data_v2 / 'feature_schema_v2.json']}
            receipt.update({
                'status': 'completed',
                'source_sha256': before,
                'baseline_sha256': baseline_hash,
                'train_rows': len(X),
                'validation_rows': len(V),
                'd_expanded': int(search.best_estimator_.named_steps['model'].d_expanded_),
                'cv_sizes': [{'train': len(a), 'validation': len(b)} for a, b in folds],
                'best_params': best_p_clean,
                'validation_metrics': metrics,
                'pipeline_reload_matches': True,
                'finished_utc': datetime.now(timezone.utc).isoformat(),
            })
            print(f'PASS linear_regression_v3 {service} ({feature_group}): {destination}', flush=True)
        except Exception as exc:
            receipt.update({'status': 'failed', 'error': str(exc)})
            raise
        finally:
            write_json(destination / 'run_manifest.json', receipt)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--service', choices=['yellow', 'green', 'both'], default='both')
    parser.add_argument('--feature-group', choices=['F0_v2', 'F_lag_v2', 'F_ts_v2', 'F2'], default='F2')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    log_path = setup_logger(args.smoke)
    services = ['yellow', 'green'] if args.service == 'both' else [args.service]
    run_train_v3(services, args.feature_group, args.smoke)
    if log_path is not None:
        logging.getLogger('linear_regression_v3').info('Hoan tat phien train V3. Xem log tai: %s', log_path)
