# 06_Baseline_va_danh_gia

Đã hoàn thành baseline và bộ đánh giá chung. Chưa huấn luyện bốn mô hình dự án.

## Code và quy tắc

- `baselines.py`: zero (luôn dự báo 0), lag_1, lag_24 và lag_168.
- `evaluation.py`: regression_metrics, make_prediction_table, score_prediction_table, make_scorers.
- lag_24/168 là 24/168 giờ thực trước thời điểm cần dự báo; không luôn là cùng giờ đồng hồ qua DST.
- Chặn dự báo âm về 0, giữ y_pred_raw, không làm tròn khi tính sai số.
- MAE là sai số tuyệt đối trung bình; RMSE là căn bậc hai sai số bình phương trung bình, nhấn mạnh các lần lệch lớn. Cả hai cùng đơn vị lượt đón trên mẫu vùng–giờ; không diễn giải RMSE là số lượt lệch trung bình hoặc phần trăm chính xác. mean_error dương là dự báo thừa, âm là thiếu.

## Chạy và mở kết quả

Từ thư mục dự án: `python Chuan_bi_chung/06_Baseline_va_danh_gia/baselines.py`.

Mặc định chỉ chấm train, validation tháng 5 và validation ba fold CV. Không mở file test tháng 6. Đầu ra tại Ket_qua:

- `Yellow/01_Train`, `Yellow/02_Validation`, `Yellow/04_CV/Fold_1..3`: mỗi baseline một Parquet dự đoán riêng. Green tương tự. Tổng 40 file.
- `baseline_metrics.csv`: 40 hàng điểm theo dịch vụ/tập/baseline.
- `baseline_cv_summary.csv`: MAE trung bình, độ lệch chuẩn ba fold (ddof=0) và RMSE trung bình. Các fold trọng số bằng nhau.
- `baseline_errors_by_zone_hour.csv`: sai số theo vùng hoặc giờ địa phương để phân tích.
- `selected_baseline.json`: baseline đối chiếu chọn chỉ bằng MAE validation tháng 5 (sau đó RMSE, rồi tên nếu đồng hạng).
- `baseline_manifest.json`: hash các file đã đọc, run_id và cờ test_evaluated=false.

Validation tháng 5: lag_168 tốt nhất trong bốn baseline cho cả hai bộ. Yellow MAE=30,768817; RMSE=48,503046. Green MAE=2,436828; RMSE=3,999227. Không dùng MAE thấp hơn của Green để kết luận mô hình Green tốt hơn Yellow vì quy mô đếm khác nhau.

## Dùng chung khi huấn luyện

Thêm thư mục bước 6 vào đường dẫn import hoặc đặt file huấn luyện cùng thư mục module, rồi import các hàm evaluation. Tạo bảng bằng `make_prediction_table(keys, y_true, y_pred, model_name, split, run_id)` và chấm bằng `score_prediction_table(table, reference_keys=keys)`.

Để kiểm tra cả đáp án, nên truyền `reference_keys=original_split_frame` (bảng gốc có pickup_count), không chỉ ba cột khóa. Hàm sẽ kiểm tra khóa/thứ tự và y_true, đồng thời chặn trộn run_id, dự đoán chưa chặn âm hoặc cột error/absolute_error không khớp.

Với GridSearchCV: dùng `scoring=make_scorers(), refit='MAE'` để việc chọn tham số cũng chặn dự báo âm giống lúc báo cáo. Điểm CV của sklearn là âm: đổi dấu mean_test_MAE/mean_test_RMSE khi đưa vào bảng sai số dương, không đổi dấu std. Không dùng một độ đo khác hoặc bỏ dòng khác nhau giữa các mô hình.

So mô hình với baseline đã cố định trên cùng tập/mẫu: % giảm MAE = 100 × (MAE_baseline − MAE_model) / MAE_baseline. Nếu baseline MAE=0 thì tỷ lệ này không xác định; báo chênh lệch tuyệt đối. Baseline không có tham số học, không cần scaler hay train; số điểm trên train chỉ là chẩn đoán.

## Khi đánh giá test cuối

Chỉ sau khi nhóm đã chốt phương án mới chạy thêm `--include-test`. Lệnh yêu cầu selected_baseline.json đã có, xác minh lựa chọn validation và hash nguồn phát triển không đổi TRƯỚC KHI mở file test. Manifest có đảo thứ tự cũng không đẩy test lên trước bước kiểm tra. Chọn baseline vẫn bằng tháng 5, không bằng test. Khi đã ghi test, code không cho chạy chế độ phát triển vào cùng thư mục đó để tránh lẫn điểm cuối với báo cáo phát triển. Lần chạy hiện tại CHƯA dùng tùy chọn này trên dữ liệu thật.

Baseline giả lập cuốn chiếu một bước: sau khi giờ trước kết thúc, số đếm của nó có thể dùng cho giờ tiếp. Không phải dự báo cả tháng mà không cập nhật lịch sử.

Kiểm thử: `python Chuan_bi_chung/07_Kiem_tra_va_ban_giao/test_buoc_6.py`.
Kiểm chứng kết quả thật: `python Chuan_bi_chung/07_Kiem_tra_va_ban_giao/kiem_chung_buoc_6.py`.

Sau rà soát: 13 ca kiểm thử bước 6 đạt; kết quả 40 bảng dự đoán và các độ đo giữ nguyên (ngoại trừ run_id của lần chạy mới). Bảng phân tích sai số theo vùng/giờ cũng được đối chiếu độc lập. Khi đang ghi, manifest mang trạng thái writing; chỉ sau khi ghi xong mới chuyển completed.
