"""Rừng ngẫu nhiên hồi quy: cấu hình thuật toán do thành viên phụ trách chỉnh sửa.

Đọc README trước khi chạy. Grid mặc định là điểm xuất phát, chưa được tối ưu.
"""
from pathlib import Path
import sys
from sklearn.ensemble import RandomForestRegressor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / '_dung_chung'))
from training import main

# Estimator hồi quy: dự đoán số lượt, không dùng bộ phân loại Classifier.
ESTIMATOR = RandomForestRegressor(random_state=42, n_jobs=1)
# model__ là tên bước 'model' trong Pipeline, để GridSearchCV chỉnh đúng tham số.
PARAM_GRID = {'model__n_estimators': [100, 200], 'model__max_depth': [10, None], 'model__min_samples_leaf': [5, 20]}
# Chỉ thử luồng: cấu hình nhỏ, kết quả ghi riêng, không coi là kết quả chính.
SMOKE_GRID = {'model__n_estimators': [5], 'model__max_depth': [3], 'model__min_samples_leaf': [20]}

if __name__ == '__main__':
    main('random_forest', 'tree', ESTIMATOR, PARAM_GRID, SMOKE_GRID, HERE)

# ĐẦU VÀO: train/validation/schema bước 5; pipeline và đánh giá dùng chung bước 5–6.
# ĐẦU RA: Ket_qua/{Yellow,Green}/<run_id>/; --smoke ghi Thu_chay/ riêng.
# DÙNG TIẾP: tổng hợp so sánh mô hình sau khi thành viên hoàn thành thí nghiệm.
# CẦN HIỂU: Bootstrap, tập hợp nhiều cây, lấy trung bình; n_estimators, max_depth, min_samples_leaf; mặc định max_features=1.0 cần giải thích và có thể thử thêm.
