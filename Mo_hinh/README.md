# Huấn luyện bốn thuật toán

Bốn thư mục tương ứng Linear Regression, Ridge, Decision Tree và Random Forest. Mỗi người phụ trách một thuật toán trên cả Yellow và Green. Chưa gán tên thành viên cụ thể.

Đọc README trong thư mục mình; code cấu hình thuật toán nằm tại đó. Luồng dùng chung trong `_dung_chung/training.py` giúp thống nhất CV, lưu pipeline, MAE/RMSE và kết quả. Mọi thành viên cần hiểu luồng này khi bảo vệ. Không sao chép dữ liệu; tất cả đọc từ bước 5, dùng tiền xử lý bước 5 và đánh giá bước 6.

Cần pandas, numpy, pyarrow, scikit-learn, scipy, joblib, threadpoolctl, tzdata. Phiên bản đã chạy ở máy này nằm trong `requirements.txt`. Chưa thử cài mới trên Colab. Khi đổi máy nên dùng môi trường Python/thư viện tương thích; joblib phụ thuộc phiên bản.

## Trình tự chung

1. Đọc hướng dẫn và chạy --smoke để xác nhận môi trường.
2. Hiểu/chỉnh grid thuật toán, chạy chính trên Yellow và Green.
3. So CV, validation, baseline; ghi giải thích và các thí nghiệm.
4. Chọn một run_id chính cho từng dịch vụ, gửi đủ code/README/kết quả.
5. Cả nhóm tổng hợp, chốt phương án; sau đó mới triển khai chấm test cuối.

Không dùng test để chọn tham số hoặc đặc trưng. Không đổi cột, cách chia, cách chấm giữa các thuật toán. Việc quan sát lịch sử các giờ trước trong validation là dự báo từng bước, không huấn luyện lại trên validation.

Kết quả chính ở Ket_qua; thử giao diện ở Thu_chay. Mỗi lần có run_id mới, manifest ghi cấu hình, hash đầu vào, kích thước CV và trạng thái. Nếu status=failed không dùng kết quả dở dang. n_jobs=1 mặc định để tránh quá tải RAM; chỉ tăng sau khi kiểm tra tài nguyên.

Mỗi run tự lưu run_configuration.json và Ma_nguon_lan_chay/ để giữ grid đầy đủ, tham số estimator, phiên bản thư viện và bản sao code đã chạy. Không thay đổi code/dữ liệu khi một lần chạy đang hoạt động.

## So sánh các bản cơ bản

[Bảng và biểu đồ bốn thuật toán cơ bản](So_sanh_co_ban/README.md): cùng F1, train tháng 1–4, validation tháng 5. Tách riêng khỏi bảng so sánh các bản mở rộng.
