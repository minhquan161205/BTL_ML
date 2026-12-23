# Bước 5 — Chia tập và tiền xử lý

Đã tách riêng Yellow và Green, không có Parquet gộp ba tập hoặc gộp hai dịch vụ.

| Tập mỗi dataset | Thời gian | Mẫu |
|---|---|---:|
| Train | 01/01–30/04/2023; mẫu đầu đủ lịch sử bắt đầu 08/01 | 27.110 |
| Validation | 01/05–31/05/2023 | 7.440 |
| Test | 01/06–30/06/2023 | 7.200 |

| CV mỗi dataset | Train | Mẫu train | Validation | Mẫu validation |
|---|---|---:|---|---:|
| Fold 1 | Tháng 1 | 5.760 | Tháng 2 | 6.720 |
| Fold 2 | Tháng 1–2 | 12.480 | Tháng 3 | 7.430 |
| Fold 3 | Tháng 1–3 | 19.910 | Tháng 4 | 7.200 |

Mỗi fold có hai file riêng. Các fold tái sử dụng lịch sử theo cửa sổ mở rộng, không phải các dataset độc lập và không cộng số dòng CV vào tổng mẫu.

## Tiền xử lý

- One-hot vùng và các biến lịch danh mục, chỉ học danh mục từ train.
- Linear/Ridge: StandardScaler cho 5 biến lịch sử số.
- Cây/Rừng/XGBoost: giữ nguyên 5 biến số, vẫn one-hot biến danh mục.
- Factory tạo đối tượng mới chưa fit. Gắn với estimator trong một sklearn Pipeline khi chạy CV/train.
- Không bàn giao ma trận scale sẵn bằng cả tháng 1–4 cho CV vì sẽ lộ thống kê vào các fold tháng 2–4.
- F0/F_lag/F1 dùng cùng mẫu; số biến gốc là 4/8/9. Trong thực nghiệm tiền xử lý trên các fold hiện tại, số cột sau one-hot là 43/47/48.

## Kiểm chứng

- Đủ 18 file: 6 tập chính và 12 tập CV, tên có dịch vụ/tập/fold rõ ràng.
- Mỗi file được đọc lại so chính xác bảng vừa ghi.
- Ghép ba tập chính khớp toàn bộ features_ready bước 4, không mất/trùng khóa.
- Mọi vùng cùng giờ thuộc cùng tập; train luôn trước validation; CV không dùng tháng 5–6.
- Các file CV khớp get_cv_indices trên file train chính.
- 11 unit test đạt sau rà soát; không để nhãn/cờ vào X. Kiểm tra thêm cờ nullable, schema thống nhất, CV trùng/thiếu vùng và sklearn thực sự refit tiền xử lý trong từng fold.
- Kiểm chứng dữ liệu thật: mean_ của scaler khớp chỉ train fold; transform validation không thay mean_; danh mục one-hot khớp train; nhánh tree giữ nguyên biến số.
- Không huấn luyện bốn mô hình; transformer fit trong kiểm chứng không được lưu/reuse cho CV của thành viên.

Sau rà soát: tái chạy và so cả 18 Parquet với bản trước, dữ liệu và ranh giới giữ nguyên; hash nguồn bước 4 không đổi. README từng tập, bản copy selected_zones.json và cấu hình tiền xử lý được sinh tự động để tránh tài liệu lệch kết quả.

Đầu vào tiếp theo của bước 6 là các file tập riêng, schema và quy tắc đánh giá chung; bước 6 chưa thực hiện.
