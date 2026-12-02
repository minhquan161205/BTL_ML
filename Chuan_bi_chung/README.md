# Chuẩn bị chung — Dự báo lượt đón taxi

## Rà soát toàn bộ nền tảng 1–6

Chạy `python Chuan_bi_chung/07_Kiem_tra_va_ban_giao/kiem_tra_nen_tang_1_den_6.py` để kiểm thử, tái tạo tuần tự và đối chiếu toàn chuỗi. Cần đủ 12 file gốc và các kết quả hiện có để so sánh trước/sau. Lệnh không huấn luyện bốn thuật toán dự án và không chấm test tháng 6.

Kết luận của lần chạy nằm tại `07_Kiem_tra_va_ban_giao/Ket_qua/Kiem_tra_nen_tang_1_6/ket_qua_tong_kiem_tra.json`; chỉ coi là thành công khi `status` bằng `passed`. Có log riêng từng giai đoạn và danh sách phiên bản thư viện đã kiểm chứng tại máy hiện tại. Thử gói ở thư mục mới dùng cùng môi trường Python, chưa thay thế kiểm tra cài đặt mới trên Colab.

Dữ liệu gốc giữ tại data_yellow/ và data_green/ ở thư mục dự án.
Mỗi bước lưu code tại thư mục bước, kết quả tại Ket_qua/, hướng dẫn tại README.md.
Các bước 1–6 đã hoàn thành ở chế độ phát triển (test tháng 6 chưa chấm). Bước 7 đã có bộ bàn giao và khung bốn mô hình tại Mo_hinh; xem hướng dẫn trong 07_Kiem_tra_va_ban_giao/README.md.

| Bước | Thư mục | Trạng thái |
|---|---|---|
| 1 | 01_Kiem_tra_du_lieu | Đã kiểm tra 12 file |
| 2 | 02_Lam_sach_du_lieu | Đã làm sạch, cách ly và gom giờ |
| 3 | 03_Chon_khu_vuc | Đã chọn 10 vùng mỗi bộ, chỉ bằng tháng 1 |
| 4 | 04_Tao_dac_trung | Đã tạo 41.750 mẫu đủ lịch sử mỗi bộ |
| 5 | 05_Chia_tap_va_tien_xu_ly | Đã tách 6 tập chính + 12 file CV, pipeline chưa fit |
| 6 | 06_Baseline_va_danh_gia | Đã có 4 baseline, MAE/RMSE/scorer và kết quả CV/validation |
| 7 | 07_Kiem_tra_va_ban_giao | Đã bàn giao nền tảng và kiểm chứng các pipeline thử trên cả ba nhóm đặc trưng |

## Chạy từ thư mục dự án

python Chuan_bi_chung/01_Kiem_tra_du_lieu/audit_raw_data.py
python Chuan_bi_chung/02_Lam_sach_du_lieu/prepare_hourly.py
python Chuan_bi_chung/03_Chon_khu_vuc/select_zones.py
python Chuan_bi_chung/04_Tao_dac_trung/build_features.py
python Chuan_bi_chung/05_Chia_tap_va_tien_xu_ly/split_data.py
python Chuan_bi_chung/06_Baseline_va_danh_gia/baselines.py

Code tự tìm dữ liệu theo vị trí thư mục dự án và ghi vào Ket_qua của bước tương ứng; không phụ thuộc thư mục làm việc khi gọi bằng đường dẫn tuyệt đối. Bước 1–2 có --root/--output; bước 3–6 có --input/--output để chỉ định vị trí khác. Bước 5 có --selection; bước 6 có --include-test chỉ dành đánh giá cuối.

Đầu vào cho bước 3: 02_Lam_sach_du_lieu/Ket_qua/yellow_hourly.parquet và green_hourly.parquet. Không dùng thống kê sáu tháng để chọn vùng. Khi đóng gói chia sẻ cần giữ cấu trúc và đặt hai thư mục dữ liệu gốc cạnh Chuan_bi_chung nếu muốn chạy lại từ đầu.

Đầu vào cho bước 4: 03_Chon_khu_vuc/Ket_qua/yellow_selected_hourly.parquet và green_selected_hourly.parquet. Hai bộ giữ danh sách vùng riêng trong selected_zones.json; cùng schema nhưng khác giá trị. Chưa tạo đặc trưng hoặc chuẩn hóa thang đo ở bước 3.

Đầu vào cho bước 5: 04_Tao_dac_trung/Ket_qua/{yellow,green}_features_ready.parquet và feature_schema.json. Chỉ các cột được liệt kê trong nhóm đặc trưng mới được đưa vào X; không dùng nhãn hoặc cờ chất lượng. Các nhóm F0/F_lag/F1 dùng chung mẫu đủ lịch sử để so sánh công bằng.

Đầu ra bước 5: Ket_qua/Yellow và Ket_qua/Green, mỗi bộ có 01_Train, 02_Validation, 03_Test và 04_CV/Fold_1..3. Dùng split_data.load_split để lấy X/y/khóa; preprocessing.make_model_pipeline để tạo pipeline chưa fit. Bước 6 sẽ chấm baseline trên các tập này, không tạo cách chia khác.

Đầu ra bước 6: 40 file dự đoán baseline riêng theo dịch vụ/tập/thuật toán, bảng MAE/RMSE, CV mean/std, phân tích lỗi và baseline đối chiếu cố định bằng tháng 5. Dùng evaluation.make_scorers cho GridSearchCV và score_prediction_table để chấm mô hình, cùng quy tắc chặn âm và không làm tròn. Không chấm test thật trước khi chốt phương án.

## Quy ước chú thích code cho mọi bước

Tổng kiểm tra lại bước 1–4: `python Chuan_bi_chung/07_Kiem_tra_va_ban_giao/tong_kiem_tra_buoc_1_den_4.py`. Lệnh cần dữ liệu gốc và kết quả đang có để tái chạy/so sánh; log và JSON nằm trong bước 7/Ket_qua/Tong_kiem_tra. Đã kiểm tra thành công 19 unit test, toàn bộ chuỗi và 86.860 dòng đặc trưng bằng phép tra thời gian/tổng tích lũy độc lập.

Mỗi file phải có mô tả mục tiêu đầu file, chú thích tiếng Việt giải thích các khối xử lý và lý do áp dụng. Cuối file ghi đầu vào (đường dẫn/cột), đầu ra (file/cột), bước tiếp theo sử dụng và giới hạn. Mọi bước triển khai sau tiếp tục theo quy ước này.
