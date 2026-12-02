# 03_Chon_khu_vuc

Đã hoàn thành. Code: `select_zones.py`; đầu vào: hai bảng hourly của bước 2.

Quy tắc chỉ dùng tháng 1: đủ 744 giờ, hoạt động ít nhất 28 ngày, trung bình ít nhất 1 lượt/giờ, không quá 50% giờ bằng 0. Lấy tối đa 10 vùng đạt chuẩn có tổng lượt lớn nhất; đồng hạng ưu tiên mã nhỏ. Đây là lựa chọn phạm vi của nhóm.

Kết quả trong `Ket_qua/`: JSON cố định danh sách, CSV thống kê/lý do loại và hai file `yellow_selected_hourly.parquet`, `green_selected_hourly.parquet` cho bước 4. Giữ nguyên danh sách ở CV/validation/test.

Chạy từ thư mục dự án: `python Chuan_bi_chung/03_Chon_khu_vuc/select_zones.py`.

Kiểm thử: `python Chuan_bi_chung/07_Kiem_tra_va_ban_giao/test_buoc_3.py`.
