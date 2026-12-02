# BTL ML — Dự báo lượt đón taxi theo khu vực và thời gian

Dự báo số lượt đón trong giờ tiếp theo của từng vùng, huấn luyện riêng trên NYC Yellow và Green Taxi tháng 1–6/2023. Bốn mô hình: Linear Regression, Ridge, Decision Tree, Random Forest. Mỗi thành viên đọc README của thuật toán mình phụ trách.

## Bắt đầu

1. Clone repo, mở terminal tại thư mục repo.
2. Chuẩn bị Python và thư viện. Môi trường đã kiểm chứng: Python 3.14.2; phiên bản thư viện ở requirements.txt. Chưa kiểm chứng cài mới trên Colab.

```powershell
python -m pip install -r requirements.txt
python Mo_hinh/01_Linear_Regression/train_linear_regression.py --smoke --service yellow
```

Sau khi chạy thử thành công, xem README mô hình để chỉnh grid và chạy chính trên cả hai dịch vụ. Thư viện/pipeline joblib cần môi trường tương thích.

## Hướng dẫn từng thành viên

| Phần | README |
|---|---|
| Linear Regression | [Hướng dẫn](Mo_hinh/01_Linear_Regression/README.md) |
| Ridge Regression | [Hướng dẫn](Mo_hinh/02_Ridge_Regression/README.md) |
| Decision Tree | [Hướng dẫn](Mo_hinh/03_Decision_Tree/README.md) |
| Random Forest | [Hướng dẫn](Mo_hinh/04_Random_Forest/README.md) |
| Bàn giao, đầu vào/đầu ra và quy tắc chung | [Hướng dẫn](Chuan_bi_chung/07_Kiem_tra_va_ban_giao/README.md) |
| Chuỗi chuẩn bị 1–6 | [Hướng dẫn](Chuan_bi_chung/README.md) |

## Repo chứa gì?

- Code kiểm tra nguồn, làm sạch, chọn vùng, tạo đặc trưng, chia tập, baseline và kiểm thử.
- Khung bốn thuật toán cùng code CV/lưu mô hình/đánh giá dùng chung.
- 18 file Parquet đã chia ở bước 5, schema/metadata tương ứng và baseline đã chọn. Các file này nhỏ, cần để thành viên clone về chạy ngay; không phải dữ liệu chuyến thô.
- README hướng dẫn, requirements.txt và .gitignore.

Không đưa slide, báo cáo, ảnh, dữ liệu gốc, pipeline đã fit, log, kết quả chạy thử hoặc ZIP vào repo. Đầu ra các bước 1–4/6/7 được tạo lại khi chạy; các README có thể mô tả những đầu ra chỉ xuất hiện sau khi chạy tương ứng.

## Quy tắc dữ liệu và đánh giá

Mỗi dịch vụ: train tháng 1–4 có 27.110 mẫu; validation tháng 5 có 7.440 mẫu; test tháng 6 có 7.200 mẫu. CV ba fold mở rộng chỉ trong train. Fit tiền xử lý trong từng fold; không shuffle hoặc tự fit scaler trên validation/test. Dự đoán âm chặn 0, không làm tròn khi tính MAE/RMSE. Dự báo từng bước được dùng lịch sử đã quan sát. Chưa chấm test cuối; chỉ thực hiện sau khi nhóm chốt phương án.

## Muốn tạo lại từ raw

Đặt sáu file `yellow_tripdata_2023-01.parquet` đến `2023-06` trong data_yellow, sáu file green tương tự trong data_green. Nguồn: [NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page). Raw không được Git theo dõi. Chạy lần lượt:

```powershell
python Chuan_bi_chung/01_Kiem_tra_du_lieu/audit_raw_data.py
python Chuan_bi_chung/02_Lam_sach_du_lieu/prepare_hourly.py
python Chuan_bi_chung/03_Chon_khu_vuc/select_zones.py
python Chuan_bi_chung/04_Tao_dac_trung/build_features.py
python Chuan_bi_chung/05_Chia_tap_va_tien_xu_ly/split_data.py
python Chuan_bi_chung/06_Baseline_va_danh_gia/baselines.py
```

Sau khi đủ các đầu ra trên, mới chạy tổng kiểm tra 1–6. Nếu dữ liệu bước 5 đổi, phải tạo lại baseline bước 6 trước khi train. Không chạy tái tạo dữ liệu đồng thời với huấn luyện.

## Kiểm tra

```powershell
python -m unittest discover -s Chuan_bi_chung/07_Kiem_tra_va_ban_giao -p "test_buoc*.py" -v
python Chuan_bi_chung/07_Kiem_tra_va_ban_giao/kiem_tra_ban_giao.py
python Chuan_bi_chung/07_Kiem_tra_va_ban_giao/kiem_tra_grid_mo_hinh.py
```

Unit test dùng dữ liệu giả; kiểm tra bàn giao dùng tập bước 5 và baseline đã có. Các kiểm tra nền tảng từ raw cần tải nguồn và tái tạo đầu ra trước. Kết quả thử ghi Thu_chay; không dùng làm kết quả chính. Phần mở rộng kiến thức ML mới để lấy điểm cộng chưa được chốt.
