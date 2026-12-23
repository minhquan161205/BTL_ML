# Rà soát mã nguồn bước 1–2

Đã đọc toàn bộ hai file, đối chiếu mục đích, chú thích, luồng dữ liệu và các phép biến đổi. Các điểm sửa dưới đây xử lý trường hợp biên; kết quả dữ liệu thực của dự án không thay đổi.

## Các lỗi và điểm chưa rõ đã sửa

| Phần | Vấn đề trước sửa | Cách sửa |
|---|---|---|
| Audit | Thiếu/lỗi file vẫn có thể kết thúc CLI với mã 0 | Trả manifest completed/incomplete; CLI mã 1 nếu chưa đủ 12 file thành công |
| Audit | File rỗng gây chia 0 khi tính tỷ lệ null | Xuất null cho tỷ lệ không xác định, vẫn thống kê 0 dòng |
| Audit | CSV lỗi hoàn toàn rỗng, pandas không đọc lại được | Giữ header file,error cả khi không có lỗi |
| Hai bước | Chuỗi mã vùng không phải số có thể gây lỗi thao tác số | Chuyển số để kiểm tra; phân biệt chuỗi lỗi với null thật, thống kê rõ ràng |
| Làm sạch | Không còn chuyến hợp lệ thì accumulator=None gây lỗi | Khởi tạo chuỗi đếm rỗng có index tương thích; vẫn tạo lưới và cờ chất lượng |
| Làm sạch | Gắn múi giờ cả các năm sai cực xa trước khi cách ly | Chỉ gắn múi giờ dòng trong tháng; dòng lệch tháng vẫn được cách ly |
| Hai bước | --output có thể trỏ vào nguồn | Chặn đầu ra trùng, nằm trong hoặc bao trùm thư mục dữ liệu gốc |
| Làm sạch | Có thể ghi dở mới phát hiện tháng sau thiếu/cột thiếu | Kiểm tra tồn tại/đọc metadata/cột bắt buộc của cả 12 file trước khi ghi |
| Thống kê vùng | observed_hours dễ bị hiểu nhầm là giờ có chuyến thật | Đổi thành usable_hours: giờ số đếm không-null, bao gồm giờ điền 0 theo giả định |
| Chú thích | Một số chú thích cũ trùng hoặc không còn đúng sau sửa | Cập nhật tiếng Việt, trạng thái trả về và đầu vào/đầu ra; bỏ chú thích lặp |

## Kiểm chứng đã thực hiện

1. Hai ca unittest đã chạy đạt, chứa nhiều phép kiểm tra: file rỗng, thiếu nguồn, chặn output vào nguồn, mã vùng chuỗi/sai/thiếu/vô cực, dòng lệch tháng, giờ DST không tồn tại, dịch vụ không có chuyến hợp lệ, giờ không có bằng chứng nguồn, cách ly qua nhiều lô, giữ hai chuyến trùng thời gian–vùng và đối chiếu số đếm.
2. Chạy lại audit toàn bộ 12 file thật; tất cả thống kê file giữ nguyên so với trước sửa.
3. Chạy lại làm sạch toàn bộ dữ liệu; mọi thống kê dịch vụ giữ nguyên, kể cả tổng giữ/cách ly.
4. Đọc lại Parquet: khóa duy nhất, số đếm không âm/không thiếu trên dữ liệu thật; lưới UTC liên tục; ngày 12/03 có đúng 23 giờ.
5. SHA-256 của cả 12 file nguồn trước và sau chạy giống hệt nhau. Chi tiết nằm trong ra_soat_buoc_1_2.json.

| Kết quả dữ liệu thật | Yellow | Green |
|---|---:|---:|
| Dòng gốc | 19.493.620 | 405.180 |
| Chuyến giữ | 19.269.389 | 403.973 |
| Chuyến cách ly | 224.231 | 1.207 |
| Dòng vùng–giờ | 1.142.209 | 1.142.209 |

## Giả định vẫn cần trình bày khi bảo vệ

- Điền 0 dựa trên giả định nguồn tháng đầy đủ ở giờ có bản ghi toàn nguồn. Đây không phải bằng chứng mọi chuyến thật đều được ghi; quality_flag thể hiện giới hạn này.
- Dòng lệch tháng được cách ly, không tự chuyển tháng; quy tắc này loại một lượng nhỏ dữ liệu có thể hợp lệ nhưng tránh tự sửa không có căn cứ.
- Không loại chuyến chỉ vì thiếu cột phụ, giá tiền âm hoặc giờ trả bất thường khi giờ đón/vùng hợp lệ; không xóa chuyến theo thời gian–vùng vì thiếu Trip ID duy nhất.
- Lưới dùng giờ có múi giờ New York. shift(24/168) là giờ thực đã trôi qua; cùng giờ đồng hồ hôm trước/tuần trước cần tra lịch riêng qua mốc DST.
- quality_flag dùng kiểm tra, không đưa thẳng vào X: cờ observed/zero phụ thuộc nhãn giờ mục tiêu.
- Chưa chọn 10 vùng, tạo đặc trưng hoặc chia tập; bước 3 phải chỉ dùng tháng 1 để chọn vùng.
- Kiểm thử đã nêu không phải bảo đảm cho mọi kiểu dữ liệu hoặc mọi giai đoạn ngoài tháng 1–6/2023.

## Mã kiểm chứng

- test_buoc_1_2.py: dữ liệu giả, không sửa nguồn thật.
- kiem_chung_du_lieu_that.py: tạo lại bước 1–2 và so với kết quả cũ, kiểm tra hash nguồn.
- Mọi file đều có chú thích đầu vào, đầu ra và phần sử dụng tiếp ở cuối.
