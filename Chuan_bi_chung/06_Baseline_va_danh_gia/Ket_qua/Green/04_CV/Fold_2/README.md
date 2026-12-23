# Dự đoán baseline — Green/04_CV/Fold_2

- green_Fold_2_validation_zero_predictions.parquet: 7,430 mẫu; baseline zero.
- green_Fold_2_validation_lag_1_predictions.parquet: 7,430 mẫu; baseline lag_1.
- green_Fold_2_validation_lag_24_predictions.parquet: 7,430 mẫu; baseline lag_24.
- green_Fold_2_validation_lag_168_predictions.parquet: 7,430 mẫu; baseline lag_168.

y_true là đáp án; y_pred_raw là dự đoán gốc; y_pred đã chặn âm về 0.
error = y_pred - y_true; absolute_error = |error|. Không làm tròn khi chấm.
Điểm tổng hợp tại baseline_metrics.csv ở Ket_qua; run_id đối chiếu baseline_manifest.json.
