"""Hồi quy tuyến tính: cấu hình thuật toán do thành viên phụ trách chỉnh sửa.

Đọc README trước khi chạy. Grid mặc định là điểm xuất phát, chưa được tối ưu.
"""
from pathlib import Path
import sys
from sklearn.linear_model import LinearRegression

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / '_dung_chung'))
from training import main

# Estimator hồi quy: dự đoán số lượt, không dùng bộ phân loại Classifier.
ESTIMATOR = LinearRegression()
# model__ là tên bước 'model' trong Pipeline, để GridSearchCV chỉnh đúng tham số.
PARAM_GRID = {'model__fit_intercept': [True, False]}
# Chỉ thử luồng: cấu hình nhỏ, kết quả ghi riêng, không coi là kết quả chính.
SMOKE_GRID = {'model__fit_intercept': [True]}

if __name__ == '__main__':
    main('linear_regression', 'linear', ESTIMATOR, PARAM_GRID, SMOKE_GRID, HERE)

# ĐẦU VÀO: train/validation/schema bước 5; pipeline và đánh giá dùng chung bước 5–6.
# ĐẦU RA: Ket_qua/{Yellow,Green}/<run_id>/; --smoke ghi Thu_chay/ riêng.
# DÙNG TIẾP: tổng hợp so sánh mô hình sau khi thành viên hoàn thành thí nghiệm.
# CẦN HIỂU: Tổng sai số bình phương, hệ số, intercept, đa cộng tuyến; phân biệt loss huấn luyện với MAE chọn mô hình.
