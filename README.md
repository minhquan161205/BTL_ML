# BTL ML — Dự báo lượt đón taxi theo khu vực và thời gian

Tình trạng hiện tại và phần đã dọn: [RA_SOAT_HE_THONG.md](RA_SOAT_HE_THONG.md).

Dự báo số lượt đón trong giờ tiếp theo của từng vùng, huấn luyện riêng trên NYC Yellow và Green Taxi tháng 1–6/2023. Bốn mô hình: Linear Regression, Ridge, Decision Tree, Random Forest. Mỗi thành viên đọc README của thuật toán mình phụ trách.

## Bắt đầu

### Huấn luyện bằng dòng lệnh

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
| Random Forest | [Hướng dẫn](Mo_hinh/04_Random_Forest/README.md) · [Test tháng 6](Mo_hinh/04_Random_Forest/rf_v2/Ket_qua/Test_thang_6/README.md) |
| Bàn giao, đầu vào/đầu ra và quy tắc chung | [Hướng dẫn](Chuan_bi_chung/07_Kiem_tra_va_ban_giao/README.md) |
| Chuỗi chuẩn bị 1–6 | [Hướng dẫn](Chuan_bi_chung/README.md) |

## Cấu trúc dự án

```text
Chuan_bi_chung/
  01_Kiem_tra_du_lieu/
  02_Lam_sach_du_lieu/
  03_Chon_khu_vuc/
  04_Tao_dac_trung/
  05_Chia_tap_va_tien_xu_ly/
  06_Baseline_va_danh_gia/
  07_Kiem_tra_va_ban_giao/
Mo_hinh/
  _dung_chung/
  ensemble/
    train.ipynb
  01_Linear_Regression/
    Bieu_do/
    train_linear_v2.py
  02_Ridge_Regression/
  03_Decision_Tree/
  04_Random_Forest/
    rf_v2/
```

Các bước trong `Chuan_bi_chung/` chạy theo thứ tự số. Bước 5 có sẵn hai bộ dữ liệu, mỗi bộ gồm 18 tệp Parquet chia theo dịch vụ, tập dữ liệu và fold. Bốn mô hình gốc và Random Forest V2 dùng `Chuan_bi_chung/05_Chia_tap_va_tien_xu_ly/Ket_qua/`. Linear Regression V2 dùng `Chuan_bi_chung/05_Chia_tap_va_tien_xu_ly/Ket_qua_v2/`.

Decision Tree lưu bản cuối trong `Mo_hinh/03_Decision_Tree/Ket_qua_chinh/`. Các mô hình khác lưu kết quả chính trong `Ket_qua/` và kết quả chạy thử trong `Thu_chay/` cạnh tệp huấn luyện. Git cho phép lưu kết quả chính của bốn thuật toán và bỏ qua `Thu_chay/`. Mã dùng chung nằm ở [Mo_hinh/_dung_chung/training.py](Mo_hinh/_dung_chung/training.py).

## Quy tắc dữ liệu và đánh giá

Mỗi dịch vụ: train tháng 1–4 có 27.110 mẫu; validation tháng 5 có 7.440 mẫu; test tháng 6 có 7.200 mẫu. CV ba fold mở rộng chỉ trong train. Fit tiền xử lý trong từng fold; không shuffle hoặc tự fit scaler trên validation/test. Dự đoán âm chặn 0, không làm tròn khi tính MAE/RMSE. Dự báo từng bước được dùng lịch sử đã quan sát. Giữ nguyên cách chia này trong mọi báo cáo. Ridge, Decision Tree và Random Forest V2 đã có điểm tháng 6. Test của Decision Tree đã từng được xem trong quá trình thử nghiệm.

## Kiểm chứng Random Forest V2

Hai mô hình đã học trên tháng 1–4. Chạy `python -B -X utf8 Mo_hinh/04_Random_Forest/rf_v2/evaluate_june.py` để đối chiếu dự báo với kết quả đã lưu, không cần huấn luyện lại. MAE tháng 6 đạt 19,7533 với Yellow và 1,7385 với Green, giảm lần lượt 41,96% và 30,15% so với cùng giờ tuần trước.

## Mở rộng tùy chọn: ensemble

1. Từ thư mục gốc, chạy `python -m pip install -r requirements.txt` trong môi trường Python của dự án.
2. Mở [Mo_hinh/ensemble/train.ipynb](Mo_hinh/ensemble/train.ipynb) trong VS Code hoặc Jupyter và chọn kernel của môi trường vừa cài.
3. Chọn **Run All** để huấn luyện riêng cho Yellow và Green. Notebook so sánh Random Forest V2, Linear V2 và boosting, rồi chọn trọng số theo MAE trung bình trên ba fold thời gian của tháng 1–4. Tháng 5 dùng để đánh giá. Tập test tháng 6 được giữ riêng.

Notebook đọc dữ liệu bước 5 đã có trong repo. Mỗi lượt chạy lưu mô hình, bảng so sánh, dự báo và kết quả CV trong `Mo_hinh/ensemble/Ket_qua/<dịch vụ>/<mã lượt chạy>/`. Tệp `pipeline.joblib` lưu mô hình kết hợp theo CV. Tệp `best_validation.json` chỉ đến phương án có MAE thấp nhất trong bốn phương án trên tháng 5. Khi dự báo, cần đủ dữ liệu từng giờ đã quan sát từ cuối train đến thời điểm dự báo.

Phần ensemble là thử nghiệm ngoài bốn thuật toán chính, không thay thế kết quả riêng của từng thành viên.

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
python -m unittest Mo_hinh.04_Random_Forest.rf_v2.test_forecast -v
python Chuan_bi_chung/07_Kiem_tra_va_ban_giao/kiem_tra_ban_giao.py
python Chuan_bi_chung/07_Kiem_tra_va_ban_giao/kiem_tra_grid_mo_hinh.py
```

Unit test dùng dữ liệu giả; kiểm tra bàn giao dùng tập bước 5 và baseline đã có. Các kiểm tra nền tảng từ raw cần tải nguồn và tái tạo đầu ra trước. Kết quả thử ghi Thu_chay; không dùng làm kết quả chính. Các lượt chạy thử có thể tạo lại bằng --smoke; không cần lưu nhiều bản trùng. Giữ riêng kết quả của bốn thuật toán chính và các thử nghiệm mở rộng.
