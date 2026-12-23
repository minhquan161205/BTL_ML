# Rà soát toàn bộ bước 6

Đã đọc evaluation.py, baselines.py, các kiểm thử/kiểm chứng, schema liên quan và hướng dẫn. Tái chạy trên dữ liệu thật và so kết quả trước/sau.

## Kết luận công thức và phương pháp

MAE/RMSE đúng định nghĩa, cùng đơn vị lượt đón; phép chia theo sai số cực đại chỉ để tránh tràn số chứ không thay độ đo. Chặn dự báo âm về 0 và không làm tròn được áp dụng thống nhất, cả trong scorer CV. Sai số có dấu là dự báo trừ thực tế.

Zero và lag_1/24/168 không cần fit, không đọc nhãn giờ mục tiêu để dự đoán. Lags là giờ thực đã trôi qua. Chọn baseline đối chiếu chỉ bằng MAE validation tháng 5; CV mean trọng số bằng nhau, std ddof=0. Chưa chấm test thật tháng 6.

## Những điểm đã sửa sau kiểm tra

| Khối | Điểm trước sửa | Cải thiện |
|---|---|---|
| Chế độ đánh giá cuối | Kiểm tra hash/lựa chọn cố định sau khi có thể đã đọc test | Xử lý hết phát triển và kiểm tra baseline/hash trước khi mở bất kỳ test nào |
| Thứ tự catalog | Có thể để test chen trước tùy thứ tự manifest | Luôn lập danh sách phát triển trước rồi mới test |
| Catalog | Kiểm tra chủ yếu số lượng 10/12 file đọc | Kiểm tra đủ 18 định danh gốc, không trùng, đường dẫn đúng loại taxi/tập và số dòng hợp lệ |
| Vector đầu vào | Chuỗi số hoặc datetime có thể bị ép thành float ngoài ý muốn | Chỉ nhận kiểu số thực; vẫn hỗ trợ Series nullable numeric có đủ giá trị |
| Bảng dự đoán | Chưa đối chiếu cột error/absolute_error hoặc run_id trộn | Chặn sai số cũ, trộn lần chạy và y_pred chưa chặn âm |
| Đáp án tham chiếu | Chỉ so khóa | Nếu truyền bảng gốc có pickup_count/y_true, đối chiếu cả đáp án; runner đã dùng |
| Ghi tệp | Nếu ngắt ghi có thể còn manifest completed cũ | Đặt trạng thái writing trước khi ghi, completed sau khi hoàn tất |
| Kiểm chứng kết quả | Chủ yếu điểm tổng thể | Đối chiếu toàn bộ bảng phân tích lỗi theo vùng/giờ với sklearn/phép tính độc lập |

## Kiểm thử và dữ liệu thật

13 ca kiểm thử bước 6 đạt, gồm các tình huống nguồn/lựa chọn validation bị sửa, manifest đảo thứ tự, catalog lặp/sai thư mục, lỗi dtype, nhãn tham chiếu sai và run_id trộn. Các ca include-test chỉ dùng tập GIẢ trong thư mục tạm; không mở test thật.

Đã chạy tiếp toàn bộ 43 ca kiểm thử bước 1–6, đều đạt. Log: kiem_thu_toan_bo_sau_ra_soat_buoc_6.log.

40 Parquet dự đoán được so với bản trước sửa bằng chữ ký các giá trị bỏ run_id: đều giữ nguyên. baseline_metrics.csv, baseline_cv_summary.csv và baseline_errors_by_zone_hour.csv giữ nguyên toàn bộ số liệu. Hash 10 tập nguồn phát triển khớp trước/sau. Baseline đối chiếu vẫn lag_168 cho Yellow và Green, với MAE validation tương ứng 30,768817 và 2,436828.

Kiểm chứng độc lập toàn bộ 40 file: dự đoán thô/chặn âm, nhãn, khóa, sai số có dấu/tuyệt đối và run_id; điểm đối chiếu sklearn; CV và bảng lỗi theo vùng/giờ. Chi tiết trong kiem_chung_buoc_6.json và ra_soat_buoc_6.json.

## Giới hạn giữ nguyên

Đây là baseline, chưa phải kết quả của bốn mô hình. Điểm tháng 5 dùng lựa chọn nên không thay điểm kiểm thử cuối. Giữ riêng test và chỉ chấm khi nhóm chốt. Không so trực tiếp MAE Yellow/Green bỏ qua khác biệt quy mô. Không gọi RMSE là số lượt lệch trung bình hoặc phần trăm chính xác. Các giả định về nguồn, điền 0, phạm vi vùng và DST vẫn theo các bước trước.
