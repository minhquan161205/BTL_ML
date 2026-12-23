# Bước 1 — Kiểm tra dữ liệu gốc taxi

Đã đọc toàn bộ 12 file tháng 1–6/2023 theo lô; không sửa/xóa dữ liệu gốc. Tất cả 12 file đọc thành công. Các thống kê dưới đây là kết quả quét từng dòng, không chỉ metadata.

| Kiểm tra | Yellow | Green |
|---|---:|---:|
| Tổng dòng | 19,493,620 | 405,180 |
| Thiếu thời gian đón | 0 | 0 |
| Thiếu mã vùng đón | 0 | 0 |
| Thời gian đón ngoài tháng ghi trên file | 478 | 60 |
| Thời gian đón ngoài 01/01–30/06/2023 | 101 | 7 |
| Mã vùng chưa xác định 264/265 | 223,773 | 1,149 |
| Mã vùng ngoài 1–265 hoặc không nguyên | 0 | 0 |
| Trả khách trước giờ đón | 984 | 0 |
| Thời lượng chuyến trên 24 giờ | 109 | 0 |
| Giờ đón 02h–03h ngày chuyển giờ mùa hè 12/03 | 0 | 0 |
| Giờ hợp lệ không có bất kỳ lượt đón trong file | 0 | 0 |

## Kết luận và việc cần làm ở bước 2

- Dữ liệu đủ điều kiện tiếp tục xử lý. Không có null ở hai cột cốt lõi, nhưng không được coi dữ liệu hoàn toàn sạch.
- Thời gian sai có cả năm 2001/2008/2009 và ngày ngoài tháng. Đưa các dòng ngoài tháng vào tệp cách ly và thống kê riêng; không tự dịch năm/ngày. Một số lệch tháng vẫn thuộc sáu tháng dự án; cần giữ nhật ký để không âm thầm đưa vào sai split hoặc đếm lặp khi ghép file. Phương án đơn giản cho bản đầu: chỉ đếm dòng thuộc đúng tháng nguồn và ghi rõ số bị loại.
- Mã 264/265 được tách riêng là vùng chưa xác định, không gộp vào một vùng địa lý thật. Loại khỏi dự báo theo vùng, giữ số liệu đối chiếu.
- Kiểu dữ liệu một số cột đổi giữa các tháng, trong đó PULocationID: ép kiểu thống nhất sau khi kiểm tra tính nguyên. Yellow đổi tên airport_fee thành Airport_fee; cột này không dùng cho mục tiêu đếm lượt đón.
- Green: ehail_fee thiếu 100%. Các cột hành khách/thanh toán/phụ phí khác cũng có null. Không xóa toàn bộ dòng chỉ vì thiếu các cột phụ không dùng cho dự báo.
- Yellow có giờ trả trước giờ đón và chuyến trên 24 giờ. Đây là dấu hiệu chất lượng bổ sung; không mặc định xóa khi thời gian đón và vùng vẫn hợp lệ, vì mục tiêu là đếm lượt đón chứ không dự báo thời lượng/giá cước.
- Không thấy lượt đón trong giờ địa phương không tồn tại 02h–03h ngày 12/03/2023. Khi dựng lưới giờ phải bỏ giờ này hoặc quản lý múi giờ minh bạch; không tự điền một giờ 0 giả. Sáu tháng có 4.343 giờ địa phương hợp lệ trong giai đoạn chuyển giờ này.
- Mỗi file có ít nhất một lượt đón ở tất cả giờ địa phương hợp lệ của tháng. Điều này chưa chứng minh nguồn không thiếu chuyến; càng không có nghĩa mọi vùng đều có chuyến mỗi giờ.
- Chưa kiểm tra trùng định danh vì không có Trip ID duy nhất. Không xóa theo cặp thời gian–vùng; nhiều chuyến thật có thể trùng hai trường đó.
- Các nhóm lỗi có giao nhau: không cộng các cột lỗi để tính số dòng bị loại. Cột valid_time_zone_in_month là số ứng viên đồng thời đúng tháng, vùng 1–263 và không thuộc giờ DST không tồn tại; chưa phải dữ liệu đã làm sạch, chưa chọn 10 vùng.

## Tệp đính kèm

- file_summary.csv: kiểm tra mỗi file, mốc thời gian nhỏ nhất/lớn nhất, số dòng và nhóm lỗi.
- column_quality.csv: schema, null, giá trị số không hữu hạn và số âm của từng cột, từng tháng. Số âm không mặc định là lỗi (ví dụ điều chỉnh tiền cước).
- pickup_zone_counts.csv: số dòng theo mã vùng của từng file, chưa chọn khu vực.
- hour_coverage.csv: lượt đón toàn bộ vùng theo giờ trong tháng; bỏ giờ DST không tồn tại khỏi lưới kỳ vọng.
- read_errors.csv: trống vì không có lỗi đọc.
- manifest.json: thời điểm chạy, phiên bản môi trường, phạm vi và giới hạn.
- audit_raw_data.py: mã nguồn tái lập; chạy từ thư mục dự án bằng `python Chuan_bi_chung/01_Kiem_tra_du_lieu/audit_raw_data.py`.
