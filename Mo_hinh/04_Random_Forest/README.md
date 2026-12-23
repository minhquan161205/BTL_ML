# Random Forest dự báo lượt đón taxi theo vùng

## Mô hình sử dụng — RF V2 F1

Dùng [rf_v2/train_random_forest.py](rf_v2/train_random_forest.py) cho Yellow và Green. Mã lượt chạy chính thức là `20261214T104804Z_3d7f77ea` trong `rf_v2/Ket_qua/Yellow/` và `rf_v2/Ket_qua/Green/`. Chỉ giữ [script V1](train_random_forest.py) ở đường dẫn cũ cho kiểm tra bàn giao và thí nghiệm so sánh cơ bản. Kết quả V1 và các lượt chạy thử được lưu riêng ngoài dự án.

Mỗi dịch vụ có 27.110 mẫu train tháng 1–4/2023. Sau khi thử các cách tạo đặc trưng trên **train**, dùng cùng 6 cấu hình cho hai dịch vụ. Chọn theo MAE trung bình thấp nhất qua 3 fold thời gian, fit lại trên toàn bộ train rồi đánh giá 7.440 mẫu tháng 5. Tháng 5 đã được xem khi phân tích V1 nên đây là kết quả validation. **Đã chấm tháng 6 trên hai pipeline gốc, không fit lại.**

### Kết quả test tháng 6/2023

Đánh giá bổ sung [theo từng vùng trên validation và test](rf_v2/Ket_qua/Danh_gia_theo_vung/README.md) giữ nguyên dự báo và cấu hình gốc. R² test tổng của Green là 0,8897, trung bình R² theo vùng là 0,6593 và riêng vùng 7 là 0,3602. Đọc cùng MAE/WAPE theo vùng để thấy khác biệt chất lượng. Báo cáo này phục vụ mô tả, không dùng để chọn lại mô hình theo test.

| Dịch vụ | Số mẫu | MAE | RMSE | R² | WAPE | MAE cùng giờ tuần trước | Giảm MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Yellow | 7.200 | 19,7533 | 29,8903 | 0,9471 | 11,07% | 34,0319 | 41,96% |
| Green | 7.200 | 1,7385 | 2,7009 | 0,8897 | 30,06% | 2,4890 | 30,15% |

Xem [báo cáo và biểu đồ](rf_v2/Ket_qua/Test_thang_6/README.md), [bảng điểm](rf_v2/Ket_qua/Test_thang_6/metrics.csv) và [biên nhận chấm test](rf_v2/Ket_qua/Test_thang_6/manifest.json). Dùng lệnh sau từ thư mục gốc để xác minh kết quả bằng hai pipeline đã lưu:

```powershell
python -B -X utf8 Mo_hinh/04_Random_Forest/rf_v2/evaluate_june.py
```

Mô hình dự báo từng giờ nối tiếp từ cuối tháng 4. Chương trình truyền F1 của tháng 5 và tháng 6 cùng nhau rồi chấm riêng 7.200 dòng tháng 6. Các lệnh huấn luyện bên dưới chỉ dùng train và validation. Biên nhận của lượt huấn luyện gốc giữ nguyên trạng thái tại thời điểm tạo.

### Validation tháng 5/2023

| Dịch vụ | MAE CV ± độ lệch chuẩn | MAE tháng 5 | RMSE tháng 5 |
|---|---:|---:|---:|
| Yellow | 18,4568 ± 0,3988 | 19,4451 | 30,1672 |
| Green | 1,7860 ± 0,0372 | 1,7866 | 2,8728 |

### Cấu hình chọn theo MAE CV

| Dịch vụ | Số cây | max_features | min_samples_leaf | Lịch sử tối đa | pool | power | smooth |
|---|---:|---:|---:|---:|---:|---:|---:|
| Yellow | 240 | 0,30 | 15 | 112 ngày | 0,25 | 0,50 | 0,10 |
| Green | 240 | 0,30 | 25 | 112 ngày | 0,80 | 0,40 | 0,10 |

Giữ bootstrap, không đặt trần độ sâu, `random_state=42`. Khi fit, dùng 6 luồng. Khi dự báo, cộng kết quả theo thứ tự cố định. Hai cấu hình đứng đầu chỉ cách nhau 0,0089 MAE CV ở Yellow và 0,0012 ở Green. Đây là các cấu hình tốt nhất theo tiêu chí đã chọn trong lưới thử nghiệm.

**Yellow.** So với baseline `lag_168`, MAE giảm 36,80%. Sai số còn cao nhất ở vùng 132 (MAE 30,63) và lúc 22 giờ (MAE 34,90). Lúc 1 giờ ngày 01/05, vùng 132 có 510 lượt trong khi mô hình dự báo 190,55 lượt. Đây là ví dụ về hạn chế khi nhu cầu tăng đột biến.

**Green.** So với baseline `lag_168`, MAE giảm 26,68%. Sai số còn cao nhất ở vùng 74 (MAE 3,47) và lúc 17 giờ (MAE 2,90). Lúc 18 giờ ngày 29/05, vùng 74 có 74 lượt, mô hình dự báo 35,36.

Cả hai có xu hướng dự báo thiếu, trung bình 1,01 lượt với Yellow và 0,24 lượt với Green mỗi vùng–giờ. Bảng đối chiếu trên máy nằm ở `rf_v2/Ket_qua/so_sanh_20261214T104804Z_3d7f77ea.csv`. Đã kiểm tra hai pipeline bằng cách nạp lại từ tiến trình mới, tính lại MAE/RMSE và so dự báo 1, 168, 360 giờ đầu với phần tương ứng khi chạy cả tháng.

## Cách chạy RF V2

Từ thư mục gốc, dùng Python có các thư viện trong `requirements.txt`. Các lượt dưới đây chạy bằng Python 3.13.5 và scikit-learn 1.8.0.

```powershell
python -m unittest Mo_hinh.04_Random_Forest.rf_v2.test_forecast -v
python Mo_hinh/04_Random_Forest/rf_v2/train_random_forest.py --service both --feature-group F1 --smoke
python Mo_hinh/04_Random_Forest/rf_v2/train_random_forest.py --service both --feature-group F1
python Mo_hinh/04_Random_Forest/rf_v2/report_by_zone.py
```

Bản nâng cấp yêu cầu F1 và dùng dữ liệu gốc ở `Chuan_bi_chung/05_Chia_tap_va_tien_xu_ly/Ket_qua/`. Tên `v2` chỉ phiên bản mô hình. Không dùng dữ liệu thời tiết hay bộ `Ket_qua_v2`. Giữ nguyên các khóa, cách chia thời gian, tiền xử lý và hàm chấm điểm của nhóm.

### Mô hình học gì?

CLI riêng của RF V2 chỉ nhận `--feature-group F1`. Các lựa chọn `F0` và `F_lag` bị từ chối trước bước đọc dữ liệu hoặc tạo thư mục chạy. RF V1 vẫn hỗ trợ ba nhóm đặc trưng như trước.

1. **Mức thường gặp.** Tại giờ t, dùng lịch sử `lag_1` để tra lượt đón cùng vùng, cùng giờ địa phương trong 84 hoặc 112 ngày trước. Ngày trùng thứ có trọng số 1. Các ngày tương tự có trọng số `pool`, giảm thêm khi liên quan tới thứ Hai, thứ Sáu hoặc cuối tuần. Trước 4 giờ sáng, dùng nhóm ngày của tối hôm trước. Giới hạn ảnh hưởng của giá trị cực đoan. Khi chưa có lịch sử phù hợp, dùng `lag_168`.
2. **Làm mượt.** `smooth` quyết định tỷ trọng của hai giờ lân cận trên **những ngày trước**. Ví dụ, để ước tính 17 giờ hôm nay, có thể dùng cả 16 giờ và 18 giờ hôm qua. Mọi giá trị đều đã có trước lúc dự báo.
3. **Thay đổi gần đây.** Từ chín cột F1, tính thêm độ lệch của các giờ đã qua so với mức thường gặp, xu hướng ngắn hạn của vùng và độ lệch chung trên 10 vùng. Vùng vẫn dùng one-hot. Khi dự báo, luôn giữ đủ lịch sử kể từ cuối tập train.
4. **Random Forest.** Gọi mức ước tính trên là b và đặt `g(x) = (x + 0,25)^power`. Rừng học phần dư `g(y) − g(b)` trên train. Khi dự báo, cộng trung bình đầu ra của các cây vào `g(b)`, đổi về đơn vị lượt đón, chặn âm và giữ số thực. Không đưa `pickup_count` hay thời gian tuyệt đối vào X.

### Điều kiện khi dự báo

Pipeline lưu lịch sử F1 của train. Mỗi lần gọi `predict`, truyền toàn bộ các giờ liên tiếp **từ giờ kế tiếp sau train** tới giờ muốn dự báo, mỗi giờ đủ 10 vùng theo mã tăng dần. Muốn lấy riêng giờ cuối, dùng 10 kết quả cuối. `predict` không thay đổi trạng thái. Không đưa một dòng riêng lẻ hoặc một tháng không nối tiếp vào mô hình.

Chạy ví dụ sau từ thư mục gốc. Hàm `load_pipeline` hỗ trợ cả các tệp Joblib đã lưu trước khi đổi tên thư mục.

```python
from pathlib import Path
import pandas as pd
from importlib import import_module
load_pipeline = import_module("Mo_hinh.04_Random_Forest.rf_v2").load_pipeline

service = "yellow"  # hoặc "green"
data = Path("Chuan_bi_chung/05_Chia_tap_va_tien_xu_ly/Ket_qua")
runs = Path("Mo_hinh/04_Random_Forest/rf_v2/Ket_qua")
pipe = load_pipeline(runs / service.capitalize() / "20261214T104804Z_3d7f77ea" / "pipeline.joblib")
val = pd.read_parquet(data / service.capitalize() / "02_Validation" / f"{service}_validation.parquet")
pred = pipe.predict(val[pipe.feature_names_in_])
```

Git cho phép lưu kết quả chính trong `rf_v2/Ket_qua/` và bỏ qua `Thu_chay/`. Khi chuyển máy, giữ cả thư mục lượt chạy và mã nguồn trong `Mo_hinh/04_Random_Forest/rf_v2/`. Chạy lại sẽ tạo mã lượt chạy khác.
