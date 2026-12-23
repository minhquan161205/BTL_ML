# Tổng kiểm tra bước 1–4

## Kết luận

Chuỗi xử lý hiện tại chạy được từ 12 file chuyến xe gốc đến hai bảng features_ready. Đường dẫn, schema, quy tắc giữ/cách ly, danh sách vùng, mốc giờ và đặc trưng nhất quán. Không phát hiện sai lệch dữ liệu mới trong lần tổng kiểm tra. Chưa có mô hình được huấn luyện nên chưa kết luận độ chính xác dự báo.

## Đã chạy thực tế

1. 19 unit test đạt (bước 1–2: 2; bước 3: 7; bước 4: 10).
2. Tái chạy kiểm tra và làm sạch toàn bộ gần 19,9 triệu dòng; số liệu khớp bản trước.
3. Tái chạy chọn vùng; danh sách, thống kê tháng 1, CSV/JSON và bảng Parquet giữ nguyên.
4. Tái tạo đặc trưng; features_all/ready bằng chính xác bản trước chạy.
5. Đối chiếu 80 mẫu đại diện, sau đó kiểm tra độc lập toàn bộ 86.860 dòng đặc trưng: lag bằng tra timestamp, rolling bằng hiệu tổng tích lũy, lịch bằng giờ/thứ địa phương.
6. Kiểm tra khóa duy nhất, tổng lượt, dòng cách ly, cùng schema, cột X không có nhãn/cờ kiểm tra; F0/F_lag/F1 dùng cùng mẫu.
7. Kiểm tra SHA-256 của cả 12 nguồn trước–sau giống nhau.

## Số liệu đối chiếu

| Giai đoạn | Yellow | Green |
|---|---:|---:|
| Chuyến gốc | 19.493.620 | 405.180 |
| Chuyến giữ sau làm sạch | 19.269.389 | 403.973 |
| Chuyến cách ly | 224.231 | 1.207 |
| Dòng lưới 263 vùng × 4.343 giờ | 1.142.209 | 1.142.209 |
| Dòng của 10 vùng đã chọn | 43.430 | 43.430 |
| Dòng chưa đủ lịch sử | 1.680 | 1.680 |
| Dòng features_ready | 41.750 | 41.750 |

Giữ + cách ly bằng gốc, từng file. Tổng pickup_count trong bảng giờ bằng số chuyến giữ. Bảng 10 vùng bằng chính xác tập con tương ứng của bảng 263 vùng; không lấy mẫu ngẫu nhiên các chuyến. Nhãn bước 4 khớp số đếm bước 3.

## Luồng hiện tại

1. Nguồn: data_yellow/, data_green/ (12 file).
2. Kiểm tra: 01_Kiem_tra_du_lieu → báo cáo/thống kê, không chỉnh nguồn.
3. Làm sạch: 02_Lam_sach_du_lieu → hourly + quarantine + nhật ký.
4. Chọn vùng: 03_Chon_khu_vuc → danh sách riêng từng bộ bằng tháng 1 + selected_hourly.
5. Tạo đặc trưng: 04_Tao_dac_trung → features_ready + feature_schema.json.
6. Đầu vào tiếp theo: bước 5 đọc features_ready/schema để chia tập và tạo pipeline tiền xử lý.

Theo kế hoạch, mỗi bộ sẽ có train tháng 1–4: 27.110 mẫu; validation tháng 5: 7.440; test tháng 6: 7.200. Bước 5 chưa triển khai. Các mốc CV phải dùng thời gian, không shuffle; bộ mã hóa/chuẩn hóa chỉ fit train từng fold.

## Những giới hạn không thể chứng minh chỉ bằng code

- Điền 0 dựa trên giả định nguồn tháng đầy đủ khi giờ đó có bản ghi toàn nguồn; không chứng minh được mọi chuyến thực đều được ghi nhận.
- Không có Trip ID duy nhất nên không khẳng định đã phát hiện mọi bản ghi trùng; không xóa chuyến chỉ vì trùng giờ/vùng.
- Lượt đón là số chuyến đã phục vụ, không đo toàn bộ nhu cầu chưa được đáp ứng.
- Chỉ 10 vùng hoạt động tương đối đều mỗi bộ; không đại diện toàn thành phố. Số 10/ngưỡng là phạm vi nhóm chọn, chưa chứng minh tối ưu.
- lag_24/168 là giờ thực đã trôi qua; khi qua DST có thể khác cùng giờ đồng hồ hôm trước/tuần trước. Lưới đã bỏ giờ không tồn tại ngày 12/03/2023.
- Đặc trưng phục vụ dự báo cuốn chiếu một bước với lịch sử cập nhật theo giờ; không diễn giải thành dự báo cả tháng mà không quan sát giờ mới.
- Các kiểm tra đạt trong dữ liệu/phạm vi hiện tại, không phải bảo đảm phần mềm không bao giờ có lỗi hoặc mô hình sẽ đạt điểm cao.

## Tái lập và bằng chứng

Chạy từ thư mục dự án:

`python Chuan_bi_chung/07_Kiem_tra_va_ban_giao/tong_kiem_tra_buoc_1_den_4.py`

Cần nguồn và các kết quả hiện tại để so sánh. Chương trình dừng nếu lỗi; lưu trạng thái running/passed/failed, hash, số liệu và log từng giai đoạn ở thư mục này. File tổng hợp: tong_kiem_tra.json. Các báo cáo rà soát chi tiết từng bước nằm ở Ket_qua của bước 7.
