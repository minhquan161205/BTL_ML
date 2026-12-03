# Yellow/04_CV/Fold_2 (V2 — Đặc trưng mở rộng)

Các file tại thư mục này:

- yellow_fold_2_train.parquet: 12,480 mẫu; 10 vùng; 2023-01-08 00:00:00-05:00 đến 2023-02-28 23:00:00-05:00.
- yellow_fold_2_validation.parquet: 7,430 mẫu; 10 vùng; 2023-03-01 00:00:00-05:00 đến 2023-03-31 23:00:00-04:00.

Dùng split_data_v2.load_split_v2 để lấy X/y/khóa; không shuffle riêng X hoặc y.
Không fit encoder/scaler trên validation/test.
