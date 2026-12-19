# Bàn giao phần chuẩn bị chung và khung bốn mô hình

## Bộ file cần gửi

Giữ `Mo_hinh/` cạnh `Chuan_bi_chung/` tại thư mục dự án. Giữ nguyên cả hai thư mục để các đường dẫn tự tìm đúng. Mỗi người sửa code và viết nhận xét ở thư mục thuật toán của mình; không sửa dữ liệu dùng chung. Không cần xóa thư mục hiện tại hoặc nhân bản dữ liệu cho từng mô hình. Hai thư mục raw chỉ cần nếu muốn chạy lại kiểm tra/làm sạch; huấn luyện đọc đầu ra bước 5.

## Phân công chính

| Nhiệm vụ | Đầu vào | Đầu ra | Cần học | Giải thích khi bảo vệ |
|---|---|---|---|---|
| Thành viên 1: Linear Regression, cả Yellow và Green | Train, validation, CV, schema, code chung | Code riêng; hai bộ kết quả chính; nhận xét | Least squares, intercept, hệ số, one-hot và scaling | Mô hình kết hợp 9 đặc trưng thế nào; vì sao hệ số không phải quan hệ nhân quả; cách chọn cấu hình |
| Thành viên 2: Ridge, cả Yellow và Green | Cùng dữ liệu và quy tắc | Code riêng; hai bộ kết quả chính; nhận xét | L2, alpha, scaling, bias/variance | Khác Linear thế nào; alpha làm gì; chọn bằng CV ra sao |
| Thành viên 3: Decision Tree, cả Yellow và Green | Cùng dữ liệu và quy tắc | Code riêng; hai bộ kết quả chính; nhận xét | Chia nút, trung bình lá, độ sâu, kích thước lá | Cây dự đoán số thay vì lớp ra sao; cách hạn chế quá khớp |
| Thành viên 4: Random Forest, cả Yellow và Green | Cùng dữ liệu và quy tắc | Code riêng; hai bộ kết quả chính; nhận xét | Bootstrap, trung bình nhiều cây, số cây, max_features | Vì sao nhiều cây có ích; khác một cây; chi phí chạy |

Đây là phân công theo thuật toán đã thống nhất. Khối lượng train khác nhau: Linear/Ridge chạy nhẹ hơn, nhưng vẫn cần thí nghiệm và giải thích; các phần mở rộng/báo cáo tổng hợp phối hợp sau, không tự suy ra rằng số thuật toán bằng nhau là khối lượng tuyệt đối bằng nhau.

## Thứ tự làm của mỗi người

1. Đọc README trong thư mục thuật toán và `_dung_chung/training.py`.
2. Cài các thư viện theo [requirements.txt](../../requirements.txt) từ thư mục gốc.
3. Chạy lệnh --smoke trong README. Nếu lỗi, đọc run_manifest/log; không lấy kết quả chạy dở.
4. Đọc/hiểu ESTIMATOR, PARAM_GRID, SMOKE_GRID; grid mặc định chỉ là điểm xuất phát. Ghi lại lý do thay đổi.
5. Chạy chính từng dịch vụ hoặc both. Xem cv_results, best_params và validation_metrics; không lấy kết quả Thu_chay làm báo cáo.
6. Ghi nhận xét, chọn một run_id cho Yellow và một cho Green. Giữ lại những lần thử khác để truy vết; không gộp điểm và pipeline từ hai lần khác nhau.
7. Gửi cả thư mục code, README nhận xét và đủ bộ kết quả của hai run_id đã chọn.

## Cấu trúc một kết quả hợp lệ

`Ket_qua/<Yellow hoặc Green>/<run_id>/` chứa:

| File | Nội dung và dùng tiếp |
|---|---|
| pipeline.joblib | Tiền xử lý + mô hình đã fit train; nạp lại dự đoán khi tổng hợp/demo |
| best_params.json | Tham số chọn bằng MAE CV trung bình; số cấu hình, số fold |
| cv_results.csv | Toàn bộ tổ hợp và điểm từng fold; mean_cv_MAE/RMSE đã đổi sang sai số dương, std giữ nguyên |
| validation_predictions.parquet | Khóa vùng–giờ, nhãn, dự đoán thô/chặn âm và sai số; dùng phân tích lỗi |
| validation_metrics.json | MAE/RMSE và thống kê của đúng bảng dự đoán |
| baseline_comparison.json | Chênh MAE mô hình trừ baseline; âm nghĩa là lỗi thấp hơn |
| run_configuration.json và Ma_nguon_lan_chay/ | Grid đầy đủ, tham số estimator, phiên bản thư viện và bản sao code của lần chạy |
| run_manifest.json | completed/failed, smoke_only, cấu hình, hash nguồn, kích thước CV và kết quả thử nạp pipeline |

Chỉ nhận run `status=completed`, `smoke_only=false`. Các lần --smoke của bước 7 chỉ xác minh chương trình hoạt động. Kết quả chính chưa được tạo trong bước bàn giao.

## Cần hiểu code ở đâu?

| Phần | Vị trí |
|---|---|
| Estimator và lưới tham số riêng | File train_*.py của thuật toán |
| Đọc X/y/khóa, chỉ định 3 fold theo thời gian | split_data.py bước 5 |
| One-hot, scaler và ghép pipeline | preprocessing.py bước 5 |
| GridSearchCV, refit train, dự đoán, lưu file | Mo_hinh/_dung_chung/training.py |
| MAE/RMSE, chặn âm, kiểm tra khóa/nhãn | evaluation.py bước 6 |
| Chọn vùng, tạo lag/rolling, làm sạch | Các file bước 1–4; cả nhóm cần hiểu luồng |

## Quy tắc thống nhất

Train tháng 1–4, validation tháng 5, test tháng 6. CV ba fold nằm trong train. Mỗi mô hình train riêng cho từng dịch vụ; không gộp hai bộ. Không tự shuffle, scale trước CV hoặc thêm pickup_count vào X. Feature mặc định F1; nếu thử F0/F_lag phải ghi đúng nhóm và giữ cùng mẫu. Dự đoán từng giờ dựa trên lịch sử đã quan sát; không phải dự báo một lần toàn tháng.

Chọn tham số bằng CV; dùng validation phân tích và lựa chọn phương án phát triển. Tách riêng bước kiểm tra huấn luyện và bước chấm test trên cấu hình đã khóa. [Bộ kết quả RF V2](../../Mo_hinh/04_Random_Forest/rf_v2/Ket_qua/Test_thang_6/README.md) có lệnh kiểm chứng riêng cho tháng 6. Không kết luận chắc chắn có điểm cao hoặc mô hình học máy phải thắng baseline.

## Kiểm chứng bàn giao

Chạy `python Chuan_bi_chung/07_Kiem_tra_va_ban_giao/kiem_tra_ban_giao.py`. Chương trình kiểm tra 20 pipeline đã lưu và nạp lại trên cả hai dịch vụ. Linear, Decision Tree và RF V1 dùng F0, F_lag, F1. RF V2 dùng F1. Ridge chạy riêng ma trận CV tạm trên train với F1/F2 và hai cách biểu diễn. Mỗi tiến trình đều chặn đọc Parquet từ 03_Test qua pandas. Kết luận/log tại Ket_qua/Ban_giao_buoc_7. Kiểm tra này có huấn luyện cấu hình thử nhỏ, không chạy grid chính và không lựa chọn mô hình cuối.

Nếu chia sẻ gói không có raw, vẫn huấn luyện được; các lệnh tái tạo bước 1–6 cần bổ sung raw. Giữ cấu trúc tên thư mục khi giải nén.
