# Checkpoint F1 cơ bản tái lập

Bốn pipeline Linear/Random Forest cho Yellow/Green được tái lập từ công thức và tham số cố định, vì repo hiện tại không còn checkpoint bản đầy đủ đã tạo bảng F1. Các tệp trong Thu_chay là smoke_only, không được dùng thay thế.

- Linear: OLS, fit_intercept=True, one-hot/StandardScaler từ factory chung.
- RF:200 cây, min_samples_leaf=5, max_depth=None, random_state=42; tham số theo bản lưu rf_v1_reference.csv (nguyên byte bảng tong_hop_20261214T044629Z.csv, giữ riêng khi upstream dọn bảng V1). n_jobs=1 để cộng dự báo theo thứ tự ổn định.
- Chỉ fit27.110 mẫu train tháng1–4. Không chọn tham số bằng May/June, không dùng test để khôi phục.
- Cả29.760 dự báo May của bốn bản khớp chuỗi đã công bố trong sai số6e-7 do web lưu sáu chữ số; MAE/RMSE khớp trong1e-7. Không sửa số liệu cũ.

Đây là checkpoint **tái lập tương đương**, không phải khôi phục nguyên byte tệp gốc. Manifest ghi recipe, hash train/validation và SHA từng artifact. Ridge F1 và Tree original vẫn ở thư mục thành viên, không sao chép hoặc fit lại.

Kiểm tra không fit: `.venv-web/Scripts/python.exe -B -X utf8 scripts/recover_basic_checkpoints.py`.
Chỉ khi thực sự cần tái tạo tệp bị thiếu mới thêm `--rebuild`; script không ghi đè checkpoint đã có và từ chối công bố nếu dự báo không khớp kết quả đã khóa.

Nạp bằng joblib trong sklearn1.8.0 và dự báo trên DataFrame F1 chín cột đúng schema. Chặn âm bằng numpy.maximum(prediction,0), như quy trình đánh giá đã dùng.
