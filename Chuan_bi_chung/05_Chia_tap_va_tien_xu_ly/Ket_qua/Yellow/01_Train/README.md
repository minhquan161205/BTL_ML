# Yellow/01_Train

Các file tại thư mục này:

- yellow_train.parquet: 27,110 mẫu; 10 vùng; 2023-01-08 00:00:00-05:00 đến 2023-04-30 23:00:00-04:00.

Dùng load_split để lấy X/y/khóa; không shuffle riêng X hoặc y.
Không fit encoder/scaler trên validation/test. Train được tái sử dụng qua các fold CV có chủ đích.
