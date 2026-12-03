"""Hồi quy tuyến tính: cấu hình thuật toán và ghi log huấn luyện.

Kế thừa quy trình chuẩn của dự án (_dung_chung/training.py) nhưng nâng cấp mô hình
tuyến tính thông qua không gian tương tác không gian-thời gian, mở rộng cơ sở
phi tuyến (Poly2 / Quantile B-Spline), biến đổi ổn định phương sai sqrt(y) và IRLS.
"""
from datetime import datetime, timezone
import hashlib
import logging
from pathlib import Path
import sys

# Tương thích Python 3.10 nếu môi trường chưa nâng lên Python 3.11+ (hashlib.file_digest).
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

# Estimator hồi quy tuyến tính mở rộng (vẫn là mô hình tuyến tính theo tham số w).
ESTIMATOR = AdaptiveLinearRegressor()

# Lưới tham số có cấu trúc để GridSearchCV đối chiếu minh bạch từ OLS cơ bản -> tối ưu:
# 1) OLS gốc (2 cấu hình) làm điểm neo so sánh trong cùng cv_results.csv
# 2) OLS + Tương tác không gian-thời gian (basic / rich)
# 3) OLS + Tương tác rich + Cơ sở phi tuyến (none / poly2 / spline) + Biến đổi mục tiêu sqrt(y)
# 4) Kết hợp IRLS (tiệm cận L1/MAE) trên cơ sở poly2 / spline
PARAM_GRID = [
    {
        'model__interaction_mode': ['none'],
        'model__num_basis': ['none'],
        'model__target_power': [1.0],
        'model__irls_steps': [0],
        'model__fit_intercept': [True, False],
    },
    {
        'model__interaction_mode': ['basic', 'rich'],
        'model__num_basis': ['none'],
        'model__target_power': [1.0],
        'model__irls_steps': [0],
        'model__fit_intercept': [True],
    },
    {
        'model__interaction_mode': ['rich'],
        'model__num_basis': ['none', 'poly2', 'spline'],
        'model__n_knots': [6],
        'model__knots': ['quantile'],
        'model__target_power': [0.5],
        'model__irls_steps': [0],
        'model__fit_intercept': [True],
    },
    {
        'model__interaction_mode': ['rich'],
        'model__num_basis': ['poly2', 'spline'],
        'model__n_knots': [6],
        'model__knots': ['quantile'],
        'model__target_power': [0.5, 1.0],
        'model__irls_steps': [3],
        'model__fit_intercept': [True],
    },
]

# Chỉ thử luồng: cấu hình nhỏ, kết quả ghi riêng vào Thu_chay/, không coi là kết quả chính.
SMOKE_GRID = {
    'model__interaction_mode': ['basic'],
    'model__num_basis': ['none'],
    'model__target_power': [1.0],
    'model__irls_steps': [0],
    'model__fit_intercept': [True],
}


def setup_training_logger(is_smoke):
    """Lưu log chi tiết từng bước fit vào thư mục Logs/ (bỏ qua ghi file khi chạy --smoke)."""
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
        logger.info('Bat dau phien train Linear Regression. Log luu tai: %s', log_path)
        return log_path
    return None


if __name__ == '__main__':
    is_smoke = '--smoke' in sys.argv
    log_path = setup_training_logger(is_smoke)
    main('linear_regression', 'linear', ESTIMATOR, PARAM_GRID, SMOKE_GRID, HERE)
    if log_path is not None:
        logging.getLogger('linear_regression_train').info('Hoan tat phien train. Xem log tai: %s', log_path)

# ĐẦU VÀO: train/validation/schema bước 5; pipeline và đánh giá dùng chung bước 5–6.
# ĐẦU RA: Ket_qua/{Yellow,Green}/<run_id>/ và file log quá trình train trong Logs/; --smoke ghi Thu_chay/.
# DÙNG TIẾP: tổng hợp so sánh mô hình và phân tích lỗi sau khi hoàn thành thí nghiệm.
# CẦN HIỂU: Tổng sai số bình phương (OLS), biến đổi ổn định phương sai sqrt(y), IRLS tiệm cận MAE,
#           tương tác tuyến tính (zone x hour, dow x hour, zone/hour x lag) và mở rộng cơ sở Spline/Poly2.
