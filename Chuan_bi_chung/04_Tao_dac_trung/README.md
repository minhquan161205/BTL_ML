# 04_Tao_dac_trung

Đã hoàn thành. Code: `build_features.py`, có chú thích tiếng Việt và đầu vào/đầu ra ở cuối.

Đầu vào: hai file `*_selected_hourly.parquet` và `selected_zones.json` bước 3.

Đặc trưng: zone_id, hour, day_of_week, is_weekend; lag_1, lag_2, lag_24, lag_168; rolling_mean_24.
Lag là giờ thực đã trôi qua, không luôn bằng cùng giờ đồng hồ địa phương qua DST.

Đầu ra tại Ket_qua: features_all (43.430 dòng/bộ), features_ready (41.750 dòng/bộ), excluded_samples (1.680 dòng/bộ), CSV ví dụ và feature_schema.json.

Sau rà soát: excluded_samples có nhãn/cờ và exclusion_reason để phân biệt thiếu lịch sử với thiếu nhãn. Các bảng features_all/ready và 9 đặc trưng không thay đổi. Đã chạy đạt 10 ca kiểm thử và đối chiếu 80 mẫu thật; báo cáo rà soát trong bước 7/Ket_qua.

Bước 5 đọc features_ready và schema để chia tập, tạo pipeline tiền xử lý. Chưa fit scaler/encoder ở bước 4. Nhãn và các cờ chất lượng không nằm trong X.

Chạy: `python Chuan_bi_chung/04_Tao_dac_trung/build_features.py`.
Kiểm thử: `python Chuan_bi_chung/07_Kiem_tra_va_ban_giao/test_buoc_4.py`.
