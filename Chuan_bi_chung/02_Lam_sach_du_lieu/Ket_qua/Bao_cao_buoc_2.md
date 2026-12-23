# Bước 2 — Làm sạch và tổng hợp theo vùng–giờ

Hoàn thành trên 12 file tháng 1–6/2023; dữ liệu gốc không bị thay đổi.

| Dataset | Dòng gốc | Chuyến giữ lại | Chuyến cách ly | Dòng vùng–giờ |
|---|---:|---:|---:|---:|
| yellow | 19,493,620 | 19,269,389 | 224,231 | 1,142,209 |
| green | 405,180 | 403,973 | 1,207 | 1,142,209 |

## Quy tắc đã áp dụng

1. Chỉ sử dụng thời gian đón và vùng để xác định chuyến hợp lệ; các cột gốc khác được giữ trong tệp cách ly nếu dòng bị loại.
2. Chuyến phải nằm trong đúng tháng tên file và có mã vùng nguyên 1–263. Mã 264/265 và thời gian lệch tháng được cách ly, không tự sửa hoặc chuyển sang file tháng khác.
3. Không xóa vì thiếu tiền cước/số khách hoặc giờ trả bất thường; không gộp các chuyến chỉ vì trùng thời gian–vùng.
4. Chuẩn hóa thời gian theo America/New_York; lưới liên tục theo giờ thực đã trôi qua. Ngày 12/03/2023 chỉ có 23 giờ; sáu tháng có 4.343 giờ. Không sinh giờ 02h giả trong ngày đó.
5. Đếm số chuyến theo service_type, zone_id, target_hour. Mỗi dòng dự báo khoảng [target_hour, target_hour + một giờ thực).
6. Tạo đủ lưới 263 mã vùng × 4.343 giờ = 1.142.209 dòng cho mỗi dataset. Chưa chọn 10 vùng, chưa tạo đặc trưng hay chia tập. Một số vùng không hoạt động có nhiều giờ 0 và sẽ được xem xét ở bước 3 bằng dữ liệu tháng 1.
7. Giờ vùng không có lượt đón được điền 0 khi toàn nguồn tháng có quan sát ở giờ đó, theo giả định nguồn đầy đủ; gắn cờ assumed_zero_source_complete. Quan sát toàn nguồn không chứng minh không thiếu chuyến. Dòng có lượt thật mang cờ observed_pickups. Nếu toàn nguồn không có bằng chứng cho giờ đó thì giữ null với cờ missing_source_evidence (lần chạy này không có).

## Kiểm chứng đã chạy

- Tổng lượt sau gom khớp số chuyến giữ lại và số ứng viên từ lần audit độc lập ở bước 1.
- Số dòng gốc = số chuyến giữ lại + số dòng cách ly, từng file.
- Tệp Parquet đầu ra đọc lại được, khóa loại taxi–vùng–giờ không trùng, số đếm không âm.
- Dòng cờ observed có số đếm dương; dòng assumed_zero có số đếm 0.
- Chuỗi giờ UTC liên tục, ngày chuyển giờ mùa hè có 23 giờ, ngày trước đó có 24 giờ.
- Số bản ghi trong các file cách ly khớp nhật ký.

## Các tệp

- yellow_hourly.parquet, green_hourly.parquet: dữ liệu đầu ra chính; 5 cột service_type, zone_id, target_hour, pickup_count, quality_flag.
- cleaning_log.csv: dòng giữ/cách ly và nhóm vấn đề theo file; các nhóm vấn đề có thể giao nhau.
- service_summary.csv: tổng hợp theo dataset.
- quarantine/: toàn bộ cột gốc của các dòng cách ly, thêm số dòng gốc (bắt đầu 1) và audit_primary_reason.
- processing_policy.json: chính sách xử lý, quy ước thời gian và giả định điền 0.
- zone_statistics_all_six_months.csv: thống kê mô tả toàn kỳ, KHÔNG dùng để chọn vùng vì có dữ liệu validation/test. Chọn vùng chỉ dùng tháng 1 ở bước 3.

Lưu ý bước đặc trưng: shift(24/168) trên lưới này biểu diễn 24/168 giờ thực đã trôi qua. Nếu muốn cùng giờ đồng hồ hôm trước/tuần trước thì cần tra theo lịch địa phương khi đi qua mốc đổi giờ mùa hè, không gọi hai định nghĩa là một.

Chạy lại từ thư mục dự án: python Chuan_bi_chung/02_Lam_sach_du_lieu/prepare_hourly.py
