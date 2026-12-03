# Yellow/04_CV/Fold_1 (V2 — Đặc trưng mở rộng)

Các file tại thư mục này:

- yellow_fold_1_train.parquet: 5,760 mẫu; 10 vùng; 2023-01-08 00:00:00-05:00 đến 2023-01-31 23:00:00-05:00.
- yellow_fold_1_validation.parquet: 6,720 mẫu; 10 vùng; 2023-02-01 00:00:00-05:00 đến 2023-02-28 23:00:00-05:00.

Dùng split_data_v2.load_split_v2 để lấy X/y/khóa; không shuffle riêng X hoặc y.
Không fit encoder/scaler trên validation/test.
