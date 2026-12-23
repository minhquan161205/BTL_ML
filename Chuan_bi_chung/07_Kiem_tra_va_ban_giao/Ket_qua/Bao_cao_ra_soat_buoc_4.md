# Rà soát toàn bộ bước 4

Đã đọc toàn bộ build_features.py, test_buoc_4.py, kiem_chung_buoc_4.py, schema, README và báo cáo. Đối chiếu dữ liệu đầu vào với metadata vùng bước 3 và kiểm tra đầu ra sẵn sàng cho bước 5.

## Kết luận

Không phát hiện lỗi công thức lag/rolling trên dữ liệu thực. Nhóm theo service_type và zone_id, sắp theo thời gian, shift trước rolling, lưới có múi giờ và kiểm tra liên tục là phù hợp nhiệm vụ dự báo một bước. Nhãn/cờ chất lượng/cờ chọn mẫu không thuộc X. Các nhóm F0/F_lag/F1 dùng cùng features_ready.

## Điểm đã bổ sung sau rà soát

| Khối | Bổ sung |
|---|---|
| Kiểu đầu vào | Chặn tên cột trùng, số phức, số đếm vượt giới hạn số nguyên biểu diễn chính xác bằng float64 trước khi shift/rolling |
| Metadata bước 3 | Kiểm tra múi giờ, danh sách mã vùng duy nhất/hợp lệ, số vùng và số dòng khớp khai báo; set() không còn che giấu danh sách có mã lặp |
| Luồng kiểm tra | Gọi hàm kiểm tra bảng trước các thao tác .dt ở bước kiểm tra phạm vi, giúp lỗi kiểu/khóa được báo rõ |
| Dòng không dùng | Thêm nhãn/cờ và exclusion_reason vào excluded_samples để phân biệt thiếu lịch sử, thiếu nhãn hoặc cả hai |
| Đọc lại đầu ra | Parquet excluded cũng được đọc lại và so chính xác, tương tự all/ready |
| Index dòng cách ly | Lần kiểm chứng đầy đủ phát hiện index cũ không khớp RangeIndex sau ghi index=False; đã reset_index và thêm kiểm thử tích hợp ghi/đọc hai bộ |
| Schema bàn giao | Ghi danh sách cột đầu ra và các lý do loại mẫu; giữ nguyên 9 đặc trưng và nhóm F0/F_lag/F1 |

## Kiểm thử đạt

Đã chạy 10 ca unittest gồm:

1. Tính tay các lag và rolling, nhiều vùng/dịch vụ, đầu vào đảo thứ tự.
2. Thay nhãn tại giờ mục tiêu và tương lai không thay X hiện tại/quá khứ.
3. Nhãn mục tiêu chưa biết vẫn history_ready; sample_usable=False vì chưa có đáp án để học.
4. Thiếu lịch sử giữ NaN; lỗ hổng giờ và khóa trùng bị chặn.
5. DST: lag_24 là 24 giờ thực, khác cùng giờ đồng hồ khi qua đổi giờ.
6. Số đếm 0 được giữ làm lịch sử hợp lệ, không coi là thiếu.
7. Đổi New York/ns sang UTC/us không đổi X; bảng đầu vào trong RAM không bị sửa.
8. Số đếm âm/lẻ/vô cực/quá lớn, vùng sai/thiếu, cờ lạ, thiếu cột, file rỗng, giờ lệch mốc hoặc thiếu múi giờ bị chặn.
9. Nhãn nullable Int64 và ba lý do loại mẫu được xử lý đúng.
10. Metadata trùng mã bị chặn; thiếu Green không tạo đầu ra Yellow dở dang; khi đủ hai bộ thì chạy được cả đường ghi/đọc Parquet và schema.

## Kiểm chứng dữ liệu thực

- Chạy lại tạo đặc trưng trên cả hai bộ. features_all và features_ready bằng chính xác bản trước sửa.
- 43.430 dòng gốc → 41.750 mẫu usable + 1.680 dòng thiếu lịch sử cho mỗi bộ.
- Nhóm đặc trưng và số mẫu từng tháng giữ nguyên; SHA-256 nguồn bước 3 khớp bản trước.
- Đối chiếu lại 80 mẫu thật từ 20 vùng tại đầu giai đoạn đủ lịch sử, hai mốc quanh DST và tháng 6: lag, rolling và nhãn đều khớp lịch sử.
- JSON, CSV ví dụ và các bảng Parquet dùng cùng schema/khóa, không đưa cột cấm vào X.
- Bằng chứng: ra_soat_buoc_4.json và kiem_chung_buoc_4.json.

## Giới hạn cần giữ khi làm bước 5–6

Chưa chuẩn hóa thang đo, chưa fit encoder/scaler và chưa chia tập. Bước 5 chỉ fit tiền xử lý trong train của mỗi fold. Cần giữ đúng cách gọi lag_24/168 là giờ thực; cùng giờ địa phương cần tra theo lịch riêng nếu bổ sung. Đánh giá là cuốn chiếu một bước, không dự báo cả tháng mà không cập nhật lịch sử. Số 0 kế thừa giả định nguồn đầy đủ từ bước 2. Các kiểm tra trên không bảo đảm mọi tình huống ngoài phạm vi thiết kế/dữ liệu.
