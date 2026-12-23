# Rà soát toàn hệ thống sau khi pull bản Linear/V2

Ngày 03/12/2026. Kết luận: nền tảng V1 và tính nhất quán các bảng V2 đã vượt qua kiểm tra. Đã sửa các lỗi giao diện/kiểm tra/truy vết xác định được. Còn vấn đề về nguồn và thời điểm sẵn có của thời tiết, cùng các hiện vật huấn luyện cũ chưa được chia sẻ; không kết luận toàn bộ V2 đã sẵn sàng vận hành hoặc không thể còn lỗi.

## Bằng chứng thực thi

| Hạng mục | Kết quả |
|---|---|
| Unit test hiện tại | 49/49 đạt, gồm 43 cũ và 6 mới |
| V1 bước 1–6 | Tái chạy toàn chuỗi; 12 raw giữ hash; phép đếm nguồn độc lập khớp; 18 split và 40 bảng baseline giữ giá trị |
| V2 đặc trưng | Kiểm độc lập 86.860 dòng trước lọc: 7 lag, 5 rolling mean, std 24, sin/cos, lịch/cao điểm theo cấu hình; tọa độ hợp lệ và cố định theo vùng |
| V2 tập chia | Đối chiếu đủ 18 file; cột chung/nhãn/thứ tự giống V1; vị trí CV và file xuất khớp |
| Kết quả đã lưu | 10 bảng dự đoán chính Linear/Decision Tree có nhãn/khóa và MAE/RMSE khớp tính lại; không coi kiểm tra điểm là huấn luyện lại |
| Khung bốn thuật toán | 24 pipeline thử (4 mô hình × 2 dịch vụ × 3 nhóm V1) đạt; chặn mở test |
| Linear V2/V3 | Mỗi phiên bản chạy smoke trên Green, đủ 3 CV fold, refit, validation và lưu/nạp pipeline |
| Grid của bốn entry point chính | 32 cấu hình, 96 fit CV giả và 4 refit; chỉ kiểm tham số hợp lệ |
| Bản sao bàn giao | Chạy không cần raw, từ cwd khác; hash baseline sai bị từ chối trước fit |
| Test tháng 6 | Chưa chấm; có đọc nhãn để kiểm dữ liệu toàn vẹn, không dùng đánh giá/chọn mô hình |

Kiểm tra lịch chỉ xác nhận code áp dụng đúng danh sách đã khai báo, chưa xác nhận danh sách đó là lịch chính thức đầy đủ. Kiểm tra thời tiết hữu hạn/ghép thời gian không xác nhận nguồn và khả năng biết trước.

## Các sửa đổi

1. Schema V2 từ chối nhóm chứa cột lạ/nhãn, cột trùng hoặc phân loại chồng chéo; preprocessor dùng cùng bộ kiểm tra với loader.
2. Frame V2 kiểm service, mã vùng, múi giờ và mốc giờ, nhãn đếm nguyên không âm/hữu hạn, thiếu danh mục.
3. Linear V2/V3 chụp hash trước fit, đối chiếu dữ liệu/baseline/code sau fit; yêu cầu baseline completed trên validation. Trước đây hash dữ liệu chỉ ghi sau fit.
4. Sửa thứ tự mixin của các estimator/transformer tự viết để sklearn nhận diện đúng mô hình hồi quy; không thay công thức fit/predict.
5. Bộ huấn luyện chung lưu thêm mã nguồn estimator tự viết (linear_basis.py) vào snapshot; trước đây thiếu file này ở Linear V1.
6. Kiểm tra grid in số cấu hình thực tế thay vì thông báo cũ 23; sau nâng cấp Linear hiện là 32 ở bốn entry point V1.
7. Bổ sung test_v2_contracts.py và kiem_chung_v2_toan_bo.py; đồng bộ README, ghi rõ giả định thời tiết và các hiện vật còn thiếu.
8. Gitignore thêm thư mục Thu_chay_v*/Ket_qua_v* của mô hình cho các file chưa được theo dõi. File kết quả đã được commit từ trước vẫn đang được Git theo dõi; không tự xóa chúng.

Giữ công thức RichLinearBasis V1 dùng indicator is_weekend=0 ở biến tên wknd; bổ sung chú thích đúng ý nghĩa, không đổi biểu diễn và làm thay đổi dự đoán lịch sử.

## Những vấn đề còn mở

### 1. Thời tiết là điểm cần quyết định trước khi chốt V2

Bộ V2 ghép thời tiết ngay giờ mục tiêu. Chưa có bằng chứng đó là forecast/nowcast đã phát hành trước lúc dự báo. Nếu là thời tiết lịch sử thực tế/reanalysis của giờ cần dự báo, không được trình bày như đầu vào đã biết khi vận hành. Không thể sửa bằng cách chỉ ghi một câu giả định. Cần chọn: cung cấp forecast đúng thời điểm; thiết kế thí nghiệm lịch sử có giới hạn rõ ràng; hoặc bỏ nhóm thời tiết rồi đánh giá lại. Không tự bỏ cột hay thay kết quả đã có trong đợt rà soát.

### 2. Thiếu dữ liệu nguồn và hiện vật để tái lập

Không có nyc_taxi_zone_coordinates.csv và nyc_zone_weather_2023.csv. Các bảng V2 đã tạo vẫn dùng được nhưng chưa tái tạo từ nguồn tại clone hiện tại. Các kết quả Linear V2/V3 đã pull thiếu pipeline.joblib, và script visualize_all_versions.py tham chiếu đầu ra V1 không có trong repo. Cần thành viên tác giả bàn giao các file liên quan hoặc chạy lại ở giai đoạn riêng. Điểm được kiểm lại từ prediction không thay thế việc tái lập toàn bộ quá trình train.

### 3. So sánh mô hình và tài liệu

V3 có Ridge, biến đổi basis và IRLS nên phải ghi đúng là Linear mở rộng. Không quy tất cả cải thiện cho việc tăng 9 lên 39 cột. Ridge/Random Forest vẫn dùng V1; cần cùng nhóm đặc trưng khi so sánh bốn thuật toán. Cột Bias biểu đồ = actual − pred, còn mean_error module chung = pred − actual; đọc đúng dấu.

## Phạm vi giữ nguyên

Không thay dữ liệu taxi, lịch chia, vùng đã chọn, công thức đặc trưng hay dự đoán lịch sử; không chạy lại grid chính của tất cả mô hình, không chấm test, chưa push/commit các sửa đổi. Giữ các thay đổi Decision Tree có từ trước lượt rà soát này.

Môi trường đã thử là máy hiện tại, chưa chứng nhận cài mới trên Colab. Tập 10 vùng và giả định giờ không có lượt bằng 0 vẫn giữ giới hạn như thiết kế V1. Không có bảo đảm về điểm môn học hoặc mọi tình huống chưa thử.

Bằng chứng: ket_luan_ra_soat.json, kiem_chung_v2.json, unit_tests.log cùng thư mục; các receipt cũ/mới được dẫn trong JSON.
