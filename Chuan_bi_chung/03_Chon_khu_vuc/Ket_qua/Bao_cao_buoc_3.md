# Bước 3 — Chọn khu vực

Đã chọn riêng cho Yellow và Green; chỉ dùng số liệu tháng 1/2023. Tháng 2–6 không tham gia chọn vùng hay điều chỉnh ngưỡng. Không dùng thống kê vùng toàn kỳ của bước 2 để chọn.

## Tiêu chí đã áp dụng

- Đủ 744 giờ số đếm trong tháng 1, không có cờ thiếu bằng chứng nguồn.
- Có ít nhất một chuyến trong ít nhất 28/31 ngày.
- Trung bình ít nhất 1 lượt/giờ.
- Không quá 50% số giờ bằng 0.
- Trong các vùng đủ điều kiện, chọn tối đa 10 vùng có tổng số lượt tháng 1 lớn nhất. Khi bằng nhau, ưu tiên mã nhỏ hơn. Không tự nới tiêu chí nếu không đủ vùng.

Đây là quy tắc phạm vi do nhóm thiết kế, không phải một chuẩn bắt buộc hay kết quả tối ưu mô hình. Các số 0 vẫn kế thừa giả định nguồn đầy đủ và cờ chất lượng của bước 2.

## Kết quả

| Dataset | Số vùng đạt chuẩn | Số vùng chọn | Dòng vùng–giờ sáu tháng |
|---|---:|---:|---:|
| Yellow | 75 | 10 | 43.430 |
| Green | 16 | 10 | 43.430 |

- Yellow, theo hạng lượt tháng 1: 132, 237, 236, 161, 186, 162, 142, 230, 138, 170.
- Green, theo hạng lượt tháng 1: 74, 75, 41, 166, 95, 82, 43, 97, 7, 244.
- Tất cả vùng được chọn có hoạt động đủ 31 ngày tháng 1.
- Dòng sáu tháng là 10 vùng × 4.343 giờ; chưa trừ lịch sử thiếu khi tạo lag. Đây chưa phải số mẫu train cuối cùng.
- Tên vùng chưa được ghép vì chưa có bảng tra tên chính thức trong đầu vào. Mã vùng là khóa chuẩn, có thể ghép tên/bản đồ sau mà không chọn lại danh sách.

## Kiểm tra

- Sau rà soát, kiểm thử bảy ca đạt: cấu hình/số đếm sai; đồng hạng và chỉ dùng tháng 1; vùng thiếu giờ/thưa; khóa trùng/cờ thiếu nguồn; đủ số dòng nhưng sai mốc giờ/mã vùng; múi giờ/đơn vị timestamp/ngưỡng biên; thiếu Green không ghi dở Yellow.
- Thay đổi rất lớn số lượt tháng 2 không làm thay đổi thống kê tháng 1 hoặc danh sách chọn trong kiểm thử.
- Đầu ra thực tế không trùng khóa, mỗi bộ đúng 10 vùng, 4.343 giờ mỗi vùng; số đếm sau lọc khớp phần tương ứng trong bước 2.

## Đầu ra và bước tiếp theo

- `{service}_january_zone_statistics.csv`: 263 vùng, thống kê tháng 1, điều kiện đạt/không đạt và lý do.
- `{service}_selected_zones.csv`: mười vùng chọn và thống kê tháng 1.
- `selected_zones.json`: tiêu chí, danh sách và quy ước cố định cho CV/validation/test.
- `yellow_selected_hourly.parquet`, `green_selected_hourly.parquet`: dữ liệu sáu tháng chỉ của các vùng chọn; giữ nguyên 5 cột bước 2.
- Bước 4 đọc hai bảng selected_hourly để tạo đặc trưng lịch, lag, rolling và nhãn.

Phạm vi kết luận là các vùng hoạt động tương đối cao và đều được chọn; không suy rộng kết quả cho toàn thành phố hoặc mọi vùng ít chuyến. Danh sách Yellow/Green không bắt buộc giống nhau. Hiện chưa huấn luyện mô hình.
