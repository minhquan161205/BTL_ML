# Rà soát toàn bộ bước 3

Đã đọc toàn bộ select_zones.py, kiểm thử, README bước 3 và README chung; đối chiếu JSON, CSV, Parquet đầu ra với hai bảng hourly bước 2. Chưa thực hiện bước 4.

## Kết luận đồng bộ

- Chỉ thống kê tháng 1 trước khi xét tiêu chí/xếp hạng. Dữ liệu tháng sau chỉ dùng lọc và kiểm tra đầu ra sau khi danh sách đã được quyết định.
- Hai bộ chung schema, quy tắc và thời gian, nhưng chọn danh sách vùng riêng. Không có yêu cầu hai danh sách giống nhau.
- Vẫn 75 vùng Yellow và 16 vùng Green đạt chuẩn; chọn 10 vùng mỗi bộ.
- Danh sách và thống kê tháng 1 giữ nguyên; Parquet sau rà soát bằng chính xác bản trước sửa và tập con tương ứng của bước 2.
- Mỗi bộ có 43.430 dòng, 4.343 giờ/vùng; cột và giá trị được giữ nguyên. Đây chưa phải X_train và chưa chuẩn hóa thang đo.
- Thông tin trên README, báo cáo, JSON, CSV và code đã thống nhất. Cập nhật đúng tùy chọn CLI bước 3 là --input/--output; bước 1–2 dùng --root/--output.

## Các điểm đã sửa sau kiểm tra từng khối code

| Khối | Điểm chưa chặt | Sửa |
|---|---|---|
| Cấu hình | require_full_january có trong cấu hình nhưng trước đây không được kiểm tra; head với số âm có thể chọn sai | Kiểm tra đủ khóa, kiểu, miền giá trị; không cho tắt điều kiện đầy đủ tháng 1 |
| Cấu trúc | Chỉ kiểm tra dt.tz, chưa báo rõ khi timestamp sai kiểu/thiếu | Yêu cầu datetime có múi giờ và không-null, báo ValueError |
| Mã vùng | Mã thiếu, không nguyên, ngoài 1–263 có thể lọt vào nhóm/ép int | Kiểm tra trước khi nhóm, không nhận kiểu bool |
| Số đếm | Vô cực hoặc số lẻ có thể gây sai phép tổng/xếp hạng | Yêu cầu số đếm đã biết là số nguyên hữu hạn không âm; null vẫn biểu diễn thiếu nguồn |
| Bao phủ tháng 1 | Đủ 744 dòng chưa đảm bảo đúng mốc đầu giờ | So chính xác với 744 mốc giờ kỳ vọng; quy đồng đơn vị timestamp ns để tránh lỗi so sánh us/ns |
| Cờ chất lượng | Cờ observed/zero chưa được đối chiếu với giá trị số đếm | observed phải >0, assumed_zero phải =0; không đạt thì vùng không đầy đủ |
| Lọc sáu tháng | Mới kiểm tra khóa và danh sách, chưa đảm bảo lưới đủ | Xác minh đúng 4.343 mốc mỗi vùng, không chọn bù vùng bằng thông tin tương lai nếu lưới lỗi |
| Ghi kết quả | Green lỗi có thể để lại kết quả Yellow đã ghi dở | Chuẩn bị/kiểm tra cả hai trước khi ghi; đọc lại Parquet đối chiếu bảng vừa ghi |
| Đường dẫn | Chưa chặn output đi vào dữ liệu gốc | Bảo vệ data_yellow/data_green; giữ chặn giao nhau giữa input và output |

## Kiểm chứng

`test_buoc_3.py` đã chạy đạt 7 ca:

1. Cấu hình không hợp lệ và số đếm âm/lẻ/vô cực.
2. Khóa trùng và thiếu bằng chứng nguồn.
3. Vùng thiếu giờ hoặc quá thưa.
4. Thiếu Green không tạo file đầu ra Yellow mới.
5. Thống kê chỉ tháng 1, đồng hạng chọn mã nhỏ; thay đổi số lượt tháng 2 không đổi kết quả.
6. Đủ 744 dòng nhưng lệch 30 phút không đạt; mã vùng sai/thiếu bị chặn.
7. UTC và New York cho cùng thống kê ngày địa phương; đơn vị us/ns; biên 50% giờ 0, trung bình 1 lượt và 28 ngày hoạt động.

`kiem_chung_buoc_3.py` đã chạy đạt trên dữ liệu thật:

- Đối chiếu danh sách JSON cũ/mới và CSV vùng chọn.
- Đối chiếu toàn bộ bảng thống kê tháng 1 cũ/mới.
- Đối chiếu chính xác hai Parquet với bản cũ và tập con bước 2.
- Hash SHA-256 của hai bảng đầu vào bước 2 giữ nguyên.
- Chi tiết: ra_soat_buoc_3.json.

## Giới hạn vẫn giữ nguyên

Số 10 và các ngưỡng là quyết định phạm vi của nhóm, chưa được chứng minh tối ưu dự báo. Kết quả chỉ đại diện các vùng đã chọn. Các giờ 0 kế thừa giả định nguồn đầy đủ từ bước 2. Không dùng quality_flag trực tiếp làm đặc trưng dự báo, không chọn lại vùng bằng validation/test. Kiểm thử không bảo đảm mọi trường hợp ngoài dữ liệu/thiết kế tháng 1–6/2023.
