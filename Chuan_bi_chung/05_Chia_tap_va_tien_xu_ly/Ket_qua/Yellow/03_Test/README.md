# Yellow/03_Test

Các file tại thư mục này:

- yellow_test.parquet: 7,200 mẫu; 10 vùng; 2023-06-01 00:00:00-04:00 đến 2023-06-30 23:00:00-04:00.

Dùng load_split để lấy X/y/khóa; không shuffle riêng X hoặc y.
Không fit encoder/scaler trên validation/test. Train được tái sử dụng qua các fold CV có chủ đích.
