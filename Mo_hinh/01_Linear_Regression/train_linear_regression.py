"""Hồi quy tuyến tính V1 (100% OLS/WLS — không điều chuẩn Ridge): cấu hình và ghi log huấn luyện."""
from datetime import datetime, timezone
import hashlib
import logging
from pathlib import Path
import sys

if not hasattr(hashlib, 'file_digest'):
    def _compat_file_digest(fileobj, digest, /):
        h = hashlib.new(digest) if isinstance(digest, str) else digest()
        while chunk := fileobj.read(65536):
            h.update(chunk)
        return h
    hashlib.file_digest = _compat_file_digest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / '_dung_chung'))

from linear_basis import AdaptiveLinearRegressor
from training import main

ESTIMATOR = AdaptiveLinearRegressor()

# Lưới tham số đối chiếu minh bạch từ OLS gốc -> tối ưu OLS/WLS (L1 & Pseudo-Huber):
PARAM_GRID = [
    {
        'model__interaction_mode': ['none'],
        'model__num_basis': ['none'],
        'model__target_power': [1.0],
        'model__irls_mode': ['none'],
        'model__irls_steps': [0],
        'model__fit_intercept': [True, False],
    },
    {
        'model__interaction_mode': ['basic', 'rich'],
        'model__num_basis': ['none'],
        'model__target_power': [1.0],
        'model__irls_mode': ['none'],
        'model__irls_steps': [0],
        'model__fit_intercept': [True],
    },
    {
        'model__interaction_mode': ['rich'],
        'model__num_basis': ['none', 'poly2', 'spline'],
        'model__n_knots': [6],
        'model__knots': ['quantile'],
        'model__target_power': [0.5],
        'model__irls_mode': ['none'],
        'model__irls_steps': [0],
        'model__fit_intercept': [True],
    },
    {
        'model__interaction_mode': ['rich'],
        'model__num_basis': ['poly2', 'spline'],
        'model__n_knots': [6],
        'model__knots': ['quantile'],
        'model__target_power': [0.5],
        'model__irls_mode': ['l1'],
        'model__irls_steps': [3],
        'model__fit_intercept': [True],
    },
    {
        'model__interaction_mode': ['rich'],
        'model__num_basis': ['poly2', 'spline'],
        'model__n_knots': [6],
        'model__knots': ['quantile'],
        'model__target_power': [0.5],
        'model__irls_mode': ['pseudo_huber'],
        'model__irls_steps': [3],
        'model__huber_delta': [0.5, 0.75],
        'model__fit_intercept': [True],
    },
]

SMOKE_GRID = {
    'model__interaction_mode': ['basic'],
    'model__num_basis': ['none'],
    'model__target_power': [1.0],
    'model__irls_mode': ['none'],
    'model__irls_steps': [0],
    'model__fit_intercept': [True],
}


def setup_training_logger(is_smoke):
    logger = logging.getLogger('linear_regression_train')
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter('%(asctime)s | %(levelname)s | %(message)s')

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if not is_smoke:
        log_dir = HERE / 'Logs'
        log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        log_path = log_dir / f'train_linear_{stamp}.log'
        file_handler = logging.FileHandler(log_path, encoding='utf-8')
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        logger.info('Bat dau phien train Linear Regression V1. Log luu tai: %s', log_path)
        return log_path
    return None


if __name__ == '__main__':
    is_smoke = '--smoke' in sys.argv
    log_path = setup_training_logger(is_smoke)
    main('linear_regression', 'linear', ESTIMATOR, PARAM_GRID, SMOKE_GRID, HERE)
    if log_path is not None:
        logging.getLogger('linear_regression_train').info('Hoan tat phien train V1. Xem log tai: %s', log_path)
