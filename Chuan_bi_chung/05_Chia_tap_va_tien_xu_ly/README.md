# 05_Chia_tap_va_tien_xu_ly

Đã hoàn thành. Không để chung các tập trong một Parquet và không trộn Yellow/Green.

## Mở file nào?

Trong `Ket_qua/Yellow/`:

- `01_Train/yellow_train.parquet`: 27.110 mẫu, tháng 1–4.
- `02_Validation/yellow_validation.parquet`: 7.440 mẫu, tháng 5.
- `03_Test/yellow_test.parquet`: 7.200 mẫu, tháng 6; giữ cho đánh giá cuối.
- `04_CV/Fold_1`, `Fold_2`, `Fold_3`: từng fold có file train và validation riêng.

Trong `Ket_qua/Green/` bố trí tương tự, tên file bắt đầu bằng `green_`, số mẫu tương ứng bằng Yellow. Hai bộ dùng danh sách vùng khác nhau.

`Ket_qua/danh_sach_cac_tap.csv` là danh mục đầy đủ 18 Parquet: 6 tập chính + 12 tập CV. Không cộng số mẫu của các fold thành tổng dữ liệu vì train được tái sử dụng có chủ đích qua các fold.

## Code dùng chung

- `split_data.py`: tái tạo các file riêng, đọc tập bằng `load_split`, lấy vị trí CV bằng `get_cv_indices`.
- `preprocessing.py`: `make_preprocessor` / `make_model_pipeline` trả đối tượng CHƯA FIT.
- `Ket_qua/feature_schema.json`: bản copy đúng schema bước 4, quy định cột X/y và nhóm đặc trưng.
- `Ket_qua/split_manifest.json`: nguồn, hash, mốc chia và đường dẫn từng tập.
- `Ket_qua/preprocessing_config.json`: cấu hình tiền xử lý, phiên bản môi trường đã kiểm chứng.
- `Ket_qua/selected_zones.json`: bản copy danh sách vùng bước 3 để đối chiếu khi bàn giao.

Mỗi file dữ liệu giữ khóa/cờ/nhãn để truy vết. `load_split(file)` chỉ trả X theo schema, y=pickup_count và các khóa riêng, không đưa cờ/nhãn vào X.

## Quy trình huấn luyện cho mỗi thành viên

1. Đọc file TRAIN bằng pandas (train_frame) và `load_split` (X_train, y_train, keys). Không sắp xếp lại riêng X hoặc y.
2. `cv = get_cv_indices(train_frame)` hoặc dùng trực tiếp các file CV đã xuất. Hai cách cho cùng mẫu và mốc chia.
3. Gọi `make_model_pipeline(estimator, feature_group='F1', family='linear')` cho Linear/Ridge; family='tree' cho Decision Tree/Random Forest/XGBoost.
4. Khi dùng GridSearchCV, truyền cả pipeline, cv đã cho và tên tham số như `model__alpha` hoặc `model__max_depth`. Tiền xử lý được fit lại trên train của từng fold. Dùng `evaluation.make_scorers()` từ bước 6 và `refit='MAE'` để quy tắc chặn dự báo âm thống nhất cả CV và báo cáo; điểm sklearn là số âm, đổi dấu mean score khi trình bày MAE/RMSE dương.
5. Sau CV, fit phương án trên train tháng 1–4, dùng validation tháng 5 để chốt. Chỉ mở test tháng 6 khi nhóm đã chốt các phương án.
6. Nếu nhóm quyết định refit tháng 1–5 trước test, ghép tại lần train cuối và ghi rõ; không ghi đè file train tháng 1–4, không dùng bản refit để CV.

## Vì sao chưa có file scale sẵn?

Scale toàn bộ train tháng 1–4 rồi dùng cho CV tháng 2/3/4 sẽ làm lộ thống kê của tháng xác thực nội bộ. Vì vậy lưu các tập ở thang đo gốc; encoder/scaler nằm trong pipeline cùng mô hình.

Biến danh mục được one-hot; biến số được StandardScaler cho linear, giữ nguyên cho tree. Với các vùng hiện tại, F0 có 43 cột sau one-hot; F_lag có 47; F1 có 48 (9 biến gốc trước mã hóa). Chỉ biết chính xác số cột sau khi fit trên train, không học danh mục bằng test. Các cột tương quan/one-hot có thể làm hệ số Linear không duy nhất; không diễn giải hệ số thành nguyên nhân, Ridge có điều chuẩn.

## Chạy lại và kiểm tra

Từ thư mục dự án: `python Chuan_bi_chung/05_Chia_tap_va_tien_xu_ly/split_data.py`.

Tái tạo cần dữ liệu/schema bước 4 và danh sách vùng bước 3. Đọc các tập và tạo pipeline chỉ cần gói bước 5 đã có Ket_qua/schema. Bản đóng gói riêng bước 5 không kèm dữ liệu gốc; bản toàn bộ giữ đủ cấu trúc các bước.

Nếu danh sách vùng nằm ở nơi khác, dùng `--selection <đường_dẫn_selected_zones.json>`. README từng tập và preprocessing_config.json được code sinh lại từ dữ liệu/cấu hình hiện tại, không cập nhật tay.

Kiểm thử: `python Chuan_bi_chung/07_Kiem_tra_va_ban_giao/test_buoc_5.py`.
Kiểm chứng dữ liệu thật: `python Chuan_bi_chung/07_Kiem_tra_va_ban_giao/kiem_chung_buoc_5.py`.

Sau rà soát, bước 5 có 11 ca kiểm thử: thêm kiểm tra cờ nullable, lịch/cờ/nhãn, CV bị trùng/thiếu vùng, schema thống nhất, tái tạo file trong thư mục độc lập và sklearn thực sự fit lại tiền xử lý từng fold. Dữ liệu trong cả 18 Parquet giữ nguyên so với trước rà soát.

Chưa huấn luyện bốn mô hình ở bước 5. Baseline và bộ chấm dùng chung hiện đã có tại bước 6.
