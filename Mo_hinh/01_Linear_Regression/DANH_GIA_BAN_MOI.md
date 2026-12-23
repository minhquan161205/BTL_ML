# Đánh giá riêng Linear sau pull 5ba2aa8 — 19/12/2026

## Kết luận

Bản mới bám phạm vi hồi quy tuyến tính rõ hơn: V1/V2 đều giải bằng sklearn LinearRegression (OLS/WLS), không còn bộ giải Ridge hoặc phạt L2 trong nhánh Linear. Chất lượng báo cáo vẫn tốt: V1 tăng nhẹ, V2 giảm nhẹ về MAE so với phiên bản trước. Chưa có bộ checkpoint/CV/dự đoán chính trên máy để tái lập đầy đủ các điểm V1/V2 mở rộng; chưa đủ điều kiện nghiệm thu kết quả cuối.

## Kết quả tháng 5 được cung cấp

Nguồn: Bieu_do/bang_so_sanh_baseline_v1_v2.csv ở commit 5ba2aa8. Đây là validation tháng 5, không phải test tháng 6.

| Mô hình | Yellow MAE | Yellow RMSE | Green MAE | Green RMSE |
|---|---:|---:|---:|---:|
| Baseline lag_168 | 30.768817 | 48.503046 | 2.436828 | 3.999227 |
| OLS gốc F1 | 24.787665 | 36.399512 | 2.058773 | 3.193721 |
| V1 mở rộng F1 | 20.560111 | 31.891292 | 1.820691 | 2.920678 |
| V2 mở rộng F2 | 20.134757 | 31.209894 | 1.780125 | 2.787842 |

V2 giảm MAE so baseline 34,56% Yellow / 26,95% Green; so OLS gốc 18,77% / 13,53%. So với V1 mới, V2 giảm MAE khoảng 2,07% Yellow / 2,23% Green; đổi lại dùng F2 và bộ biến đổi phức tạp hơn. Không quy riêng mức cải thiện này cho thuật toán vì đầu vào cũng khác.

## So với bản trước pull

| Phiên bản | Yellow MAE trước → sau | Green MAE trước → sau |
|---|---|---|
| V1 mở rộng | 20.603264 → 20.560111; giảm 0,21% | 1.827789 → 1.820691; giảm 0,39% |
| V2 mở rộng | 19.840999 → 20.134757; tăng 1,48% | 1.768066 → 1.780125; tăng 0,68% |

OLS gốc và baseline giữ nguyên. Green V2 có RMSE giảm rất nhẹ 2.788430 → 2.787842 dù MAE tăng. Không kết luận V2 kém mọi chỉ số.

Cả bộ giải, cấu trúc đặc trưng và grid đều thay đổi, nên không thể quy toàn bộ chênh lệch cho riêng việc bỏ Ridge. Chấp nhận một mức giảm MAE nhỏ để bám nhiệm vụ là hợp lý nếu tiêu chí nhóm ưu tiên rõ ràng.

## Đánh giá phương pháp

- V1: F1, tương tác không gian/thời gian, spline/đa thức, biến đổi nhãn và IRLS. V2: F2 (21 đầu vào), tương tác chọn lọc, spline/đa thức, tùy chọn tỉa khối tương tác và Pseudo-Huber IRLS.
- Lõi giải hệ số đều là LinearRegression. Pseudo-Huber cập nhật trọng số rồi giải WLS; không có phạt Ridge/Lasso.
- Thuật ngữ cần chính xác: đây là hồi quy tuyến tính trên không gian đặc trưng biến đổi, có thể biến đổi cả nhãn; không phải OLS nguyên thủy trên 9 đầu vào. OLS gốc vẫn có trong grid làm đối chứng.
- IRLS chạy trên thang nhãn đã biến đổi khi target_power khác 1; không khẳng định đang trực tiếp tối thiểu MAE trên thang số lượt đón gốc, cũng không có chứng minh hội tụ tối ưu sau 3 bước.
- Pipeline được clone và fit trong từng fold thời gian; V2 đặt preprocessor xuất DataFrame cho bộ biến đổi gọi theo tên cột. Không thấy đường đọc June trong các hàm train đã kiểm tra.
- V1 có 13 ứng viên, V2 có 17 ứng viên trong grid mới. CV chỉ lựa chọn trong tập ứng viên này, không chứng minh tối ưu toàn cục.

## Kiểm chứng thực tế đã làm

1. Kiểm tra set_params/clone cho cả 13 cấu hình V1 và 17 cấu hình V2.
2. Fit OLS gốc trên đầy đủ train Jan–Apr của hai dịch vụ, chấm May: khớp CSV tới sai số số học.
3. Chạy sáu ca kỹ thuật: V1 rich+spline+Pseudo-Huber, V2 full+poly2+Pseudo-Huber, V2 slim+Pseudo-Huber, trên cả hai dịch vụ. Mỗi ca chỉ dùng 3.360 mẫu học tháng 1 và 240 mẫu dự đoán tiếp theo trong tháng 1.
4. Sáu ca đều cho dự đoán hữu hạn; dự đoán tiền tố/đảo thứ tự nhất quán; thêm cột nhãn giả vào đầu vào không làm đổi dự đoán; lưu/nạp joblib khớp; scaler mean khớp phần train đã dùng. Bộ giải thật sự là LinearRegression.
5. Không sửa mã, không chạy lại full grid, không chấm June, không thay kết quả chính. Tệp kết quả kỹ thuật nằm trong outputs/review_linear_5ba2aa8/.

Các ca kỹ thuật không chứng minh các mô hình được chọn ở run chính hoặc các điểm mở rộng trong CSV đã được tái lập. Thiếu best_params/CV/checkpoint nên chưa biết đủ cấu hình chiến thắng và không tự đoán cấu hình để gán cùng kết quả.

## Hạn chế cần xử lý để hoàn thiện

- Thiếu checkpoint, bảng CV, best_params và bảng dự đoán V1/V2 chính trên máy. Năm biểu đồ và CSV tổng hợp chưa thay thế được các bằng chứng này.
- README còn ghi run 20261203, điểm V1 cũ và thiếu mô tả tham số mới; script vẽ đã đổi sang run 20261216. Phải thống nhất một nguồn kết quả hiện hành.
- Chưa có điểm test June của bản Linear mới; cần khóa lựa chọn trước khi chấm.
- F2 dùng thời tiết giờ đích lưu sẵn; giả định nowcast/forecast sẵn có chưa được xác minh bằng dữ liệu có thời điểm phát hành. Hai CSV nguồn thời tiết/tọa độ vẫn thiếu.
- V2 ghi hash dữ liệu ở cuối quá trình fit, chưa có đối chiếu hash dữ liệu trước–sau như bộ huấn luyện chung. Vì vậy biên nhận hiện tại không đủ tự chứng minh đầu vào không đổi trong lúc chạy.
- V1 phụ thuộc thứ tự cố định của khối 43 cột one-hot. Đúng với dữ liệu chuẩn hiện tại, nhưng không nên coi là transformer tổng quát cho mọi số vùng/danh mục.
- Không có L2 không có nghĩa hết đa cộng tuyến. Trên sáu ca kỹ thuật, rank nhỏ hơn số cột (ví dụ V2 full 841/1016 trên mẫu đã thử). Điều này không tự làm dự đoán sai vì OLS dùng nghiệm least-squares, nhưng không nên diễn giải từng hệ số như tác động độc lập/nhân quả hoặc khẳng định đã loại hết cộng tuyến.

Các lỗi tương thích với Ridge và notebook ensemble là vấn đề tích hợp riêng do thay giao diện của bộ biến đổi. Chúng không chứng minh bộ giải Linear mới bị sai, nhưng phải xử lý trước nghiệm thu toàn hệ thống.

## Đánh giá cuối

Về bám thuật toán: tốt hơn bản trước vì ranh giới OLS/WLS được thể hiện rõ trong mã.

Về chất lượng: V2 mới vẫn là bản tốt nhất trong ba mức Linear được báo cáo trên May; cải thiện có ý nghĩa về độ lớn so với OLS gốc. Đổi lại V2 phức tạp hơn và chưa có test độc lập để kết luận cuối.

Về bàn giao: chưa hoàn tất. Ưu tiên lấy đủ artifacts của run mới, đồng bộ README và chấm test sau khi khóa cấu hình; chưa cần tiếp tục sửa để săn thêm vài phần trăm validation.
