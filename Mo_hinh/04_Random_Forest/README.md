# Random Forest dự báo lượt đón taxi theo vùng

## Bản khuyến nghị — RF V2

Dùng [rf_v2/train_random_forest.py](rf_v2/train_random_forest.py) cho Yellow và Green. Mã lượt chạy chính thức là `20261214T104804Z_3d7f77ea` trong `rf_v2/Ket_qua/Yellow/` và `rf_v2/Ket_qua/Green/`. Giữ lại [mã V1](train_random_forest.py) và các lượt chạy ban đầu để đối chiếu.

Mỗi dịch vụ có 27.110 mẫu train tháng 1–4/2023. Sau khi thử các cách tạo đặc trưng trên **train**, dùng cùng 6 cấu hình cho hai dịch vụ. Chọn theo MAE trung bình thấp nhất qua 3 fold thời gian, fit lại trên toàn bộ train rồi đánh giá 7.440 mẫu tháng 5. Tháng 5 đã được xem khi phân tích V1 nên đây là kết quả validation. **Đã chấm tháng 6 trên hai pipeline gốc, không fit lại.**

### Kết quả test tháng 6/2023

| Dịch vụ | Số mẫu | MAE | RMSE | R² | WAPE | MAE cùng giờ tuần trước | Giảm MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Yellow | 7.200 | 19,7533 | 29,8903 | 0,9471 | 11,07% | 34,0319 | 41,96% |
| Green | 7.200 | 1,7385 | 2,7009 | 0,8897 | 30,06% | 2,4890 | 30,15% |

Xem [báo cáo và biểu đồ](rf_v2/Ket_qua/Test_thang_6/README.md), [bảng điểm](rf_v2/Ket_qua/Test_thang_6/metrics.csv) và [biên nhận chấm test](rf_v2/Ket_qua/Test_thang_6/manifest.json). Dùng lệnh sau từ thư mục gốc để xác minh kết quả bằng hai pipeline đã lưu:

```powershell
python -B -X utf8 Mo_hinh/04_Random_Forest/rf_v2/evaluate_june.py
```

Mô hình dự báo từng giờ nối tiếp từ cuối tháng 4. Chương trình truyền F1 của tháng 5 và tháng 6 cùng nhau rồi chấm riêng 7.200 dòng tháng 6. Các lệnh huấn luyện bên dưới chỉ dùng train và validation. Biên nhận của lượt huấn luyện gốc giữ nguyên trạng thái tại thời điểm tạo.

| Dịch vụ | Phiên bản | MAE CV ± độ lệch chuẩn | MAE tháng 5 | RMSE tháng 5 | Giảm MAE so với V1 chính |
|---|---|---:|---:|---:|---:|
| Yellow | V1 F1 | 22,6428 ± 0,9479 | 23,2154 | 35,0522 | — |
| Yellow | **V2 F1** | **18,4568 ± 0,3988** | **19,4451** | **30,1672** | **16,24%** |
| Green | V1 F0 | 1,9608 ± 0,1086 | 1,9495 | 3,2383 | — |
| Green | V1 F1 | 2,0056 ± 0,0614 | 1,9320 | 2,9799 | — |
| Green | **V2 F1** | **1,7860 ± 0,0372** | **1,7866** | **2,8728** | **8,36%** |

### Cấu hình chọn theo MAE CV

| Dịch vụ | Số cây | max_features | min_samples_leaf | Lịch sử tối đa | pool | power | smooth |
|---|---:|---:|---:|---:|---:|---:|---:|
| Yellow | 240 | 0,30 | 15 | 112 ngày | 0,25 | 0,50 | 0,10 |
| Green | 240 | 0,30 | 25 | 112 ngày | 0,80 | 0,40 | 0,10 |

Giữ bootstrap, không đặt trần độ sâu, `random_state=42`. Khi fit, dùng 6 luồng. Khi dự báo, cộng kết quả theo thứ tự cố định. Hai cấu hình đứng đầu chỉ cách nhau 0,0089 MAE CV ở Yellow và 0,0012 ở Green. Đây là các cấu hình tốt nhất theo tiêu chí đã chọn trong lưới thử nghiệm.

**Yellow.** MAE giảm ở cả 10 vùng, cả 31 ngày và cả 24 khung giờ khi tổng hợp riêng theo từng chiều. RMSE giảm 13,94% so với V1. So với baseline `lag_168`, MAE giảm 36,80%. Sai số còn cao nhất ở vùng 132 (MAE 30,63) và lúc 22 giờ (MAE 34,90). Lúc 1 giờ ngày 01/05, vùng 132 có 510 lượt trong khi mô hình dự báo 190,55 lượt. Đây là ví dụ về hạn chế khi nhu cầu tăng đột biến.

**Green.** So với V1 F0, MAE giảm ở cả 10 vùng, ở 27/31 ngày và cả 24 khung giờ. RMSE giảm 11,29%. Nếu chỉ so cùng F1, MAE giảm 7,53% và RMSE giảm 3,59%. So với baseline `lag_168`, MAE giảm 26,68%. Sai số còn cao nhất ở vùng 74 (MAE 3,47) và lúc 17 giờ (MAE 2,90). Lúc 18 giờ ngày 29/05, vùng 74 có 74 lượt, mô hình dự báo 35,36.

Cả hai có xu hướng dự báo thiếu, trung bình 1,01 lượt với Yellow và 0,24 lượt với Green mỗi vùng–giờ. Bảng đối chiếu trên máy nằm ở `rf_v2/Ket_qua/so_sanh_20261214T104804Z_3d7f77ea.csv`. Đã kiểm tra hai pipeline bằng cách nạp lại từ tiến trình mới, tính lại MAE/RMSE và so dự báo 1, 168, 360 giờ đầu với phần tương ứng khi chạy cả tháng.

## Cách chạy bản nâng cấp

Từ thư mục gốc, dùng Python có các thư viện trong `requirements.txt`. Các lượt dưới đây chạy bằng Python 3.13.5 và scikit-learn 1.8.0.

```powershell
python -m unittest Mo_hinh.04_Random_Forest.rf_v2.test_forecast -v
python Mo_hinh/04_Random_Forest/rf_v2/train_random_forest.py --service both --feature-group F1 --smoke
python Mo_hinh/04_Random_Forest/rf_v2/train_random_forest.py --service both --feature-group F1
```

Bản nâng cấp yêu cầu F1 và dùng dữ liệu gốc ở `Chuan_bi_chung/05_Chia_tap_va_tien_xu_ly/Ket_qua/`. Tên `v2` chỉ phiên bản mô hình. Không dùng dữ liệu thời tiết hay bộ `Ket_qua_v2`. Giữ nguyên các khóa, cách chia thời gian, tiền xử lý và hàm chấm điểm của nhóm.

### Mô hình học gì?

1. **Mức thường gặp.** Tại giờ t, dùng lịch sử `lag_1` để tra lượt đón cùng vùng, cùng giờ địa phương trong 84 hoặc 112 ngày trước. Ngày trùng thứ có trọng số 1. Các ngày tương tự có trọng số `pool`, giảm thêm khi liên quan tới thứ Hai, thứ Sáu hoặc cuối tuần. Trước 4 giờ sáng, dùng nhóm ngày của tối hôm trước. Giới hạn ảnh hưởng của giá trị cực đoan. Khi chưa có lịch sử phù hợp, dùng `lag_168`.
2. **Làm mượt.** `smooth` quyết định tỷ trọng của hai giờ lân cận trên **những ngày trước**. Ví dụ, để ước tính 17 giờ hôm nay, có thể dùng cả 16 giờ và 18 giờ hôm qua. Mọi giá trị đều đã có trước lúc dự báo.
3. **Thay đổi gần đây.** Từ chín cột F1, tính thêm độ lệch của các giờ đã qua so với mức thường gặp, xu hướng ngắn hạn của vùng và độ lệch chung trên 10 vùng. Vùng vẫn dùng one-hot. Đây là mô hình có bộ nhớ lịch sử, dùng nhiều ngữ cảnh hơn V1 dù cùng nhận F1.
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

Git cho phép lưu kết quả chính trong `Ket_qua/` và bỏ qua `Thu_chay/`. Khi chuyển máy, giữ cả thư mục lượt chạy và mã nguồn trong `Mo_hinh/04_Random_Forest/rf_v2/`. Chạy lại sẽ tạo mã lượt chạy khác.

## Tài liệu bản V1

Các lệnh, thông số và kết quả dưới đây dành cho bản V1 để tái lập đối chứng.

## 1. Trạng thái V1

Đã huấn luyện riêng cho Yellow và Green trên dữ liệu `Ket_qua` của bước 5. Kết quả và phân tích ở [mục 7](#ket-qua). V1 dừng ở validation. Bản được chọn để chấm test là RF V2.

Để tái lập, chạy **`train_random_forest.py`** với các lệnh ở mục 3 và 7. Không cần chạy lại bước 1–6.

## 2. Đầu vào đã chuẩn bị

Giữ `Mo_hinh/` và `Chuan_bi_chung/` cạnh nhau trong thư mục `BTL`. Không cần raw để train. Dữ liệu đọc tại:

```text
Chuan_bi_chung/05_Chia_tap_va_tien_xu_ly/Ket_qua/
  Yellow/01_Train/yellow_train.parquet
  Yellow/02_Validation/yellow_validation.parquet
  Green/01_Train/green_train.parquet
  Green/02_Validation/green_validation.parquet
```

| Phần | Nội dung |
|---|---|
| Một mẫu | Một vùng tại đầu giờ dự báo; y đếm lượt đón trong giờ đó |
| Train | Tháng 1–4/2023, 27.110 mẫu mỗi bộ |
| Validation | Tháng 5/2023, 7.440 mẫu mỗi bộ |
| Test — chỉ chấm V2 | Tháng 6/2023, 7.200 mẫu mỗi bộ; script này không đọc |
| Phạm vi | 10 vùng riêng mỗi dịch vụ; hai bộ cùng schema nhưng khác số lượt và có thể khác vùng |

X mặc định **F1 gồm 9 cột**:

| Đặc trưng | Ý nghĩa |
|---|---|
| zone_id | Mã vùng; là danh mục, không coi là khoảng cách số học |
| hour, day_of_week, is_weekend | Giờ 0–23; thứ 0=thứ Hai đến 6=Chủ nhật; cờ cuối tuần |
| lag_1, lag_2, lag_24, lag_168 | Số lượt của vùng cách thời điểm dự báo 1, 2, 24, 168 giờ đã trôi qua |
| rolling_mean_24 | Trung bình số lượt của 24 giờ trước; không chứa giờ đang dự báo |

Nhãn **y = pickup_count**. Không đưa nhãn, timestamp hoặc cờ quản lý vào X. Tiền xử lý: One-hot 4 cột phân loại, giữ nguyên thang đo 5 cột số; cây không cần StandardScaler. Tiền xử lý chỉ fit trên train của mỗi fold.

## 3. Chạy theo thứ tự

Mở terminal tại **BTL**, không phải bên trong thư mục thuật toán. Dùng môi trường có pandas, numpy, pyarrow, scikit-learn, scipy, joblib, threadpoolctl, tzdata. Phiên bản đã kiểm chứng nằm trong `requirements.txt`; chưa kiểm chứng cài mới trên Colab.

**A. Thử luồng trước:**

```powershell
python Mo_hinh/04_Random_Forest/train_random_forest.py --smoke --service yellow
```

Cần thấy `PASS`; kết quả nằm trong `Thu_chay/Yellow/<run_id>/`. Smoke vẫn dùng dữ liệu thật nhưng chỉ một cấu hình nhỏ; không lấy điểm này làm kết quả chính.

**B. Đọc cấu hình ở mục 4, rồi chạy chính:**

```powershell
python Mo_hinh/04_Random_Forest/train_random_forest.py --service both
```

Muốn chạy riêng, thay `both` bằng `yellow` hoặc `green`. Không cần tự viết vòng lặp CV hay tự fit scaler. Mỗi lần chạy tạo run_id mới, không ghi đè lần trước.

## 4. Cấu hình V1

- `ESTIMATOR`: đối tượng thuật toán. Giữ đúng mô hình hồi quy được giao.
- `PARAM_GRID`: tham số cho thí nghiệm chính. Tiền tố `model__` chỉ bước model trong Pipeline.
- `SMOKE_GRID`: cấu hình thử luồng; không dùng để thay thế tìm tham số chính.
- Không tự sửa `_dung_chung/training.py`, schema, chia tập hoặc cách tính điểm riêng cho mô hình mình; nếu cần đổi, thống nhất với nhóm.

| Tham số hiện có | Giá trị thử | Cần hiểu |
|---|---|---|
| `n_estimators` | `[100, 200]` | Số cây; tăng số cây thường tăng thời gian chạy. |
| `max_depth` | `[10, None]` | Độ sâu mỗi cây; None không đặt trần độ sâu. |
| `min_samples_leaf` | `[5, 20]` | Số mẫu tối thiểu ở lá của mỗi cây. |

Grid hiện tại có **8 cấu hình**. Mỗi bộ chạy **24 lượt fit CV + 1 lượt refit** trên toàn bộ train. Đây là grid khởi đầu, chưa phải tham số tối ưu đã chốt.

Đã chạy đủ 8 tổ hợp với `n_jobs=1`, `random_state=42` và `max_features=1.0`. Giữ nguyên mã huấn luyện và cách đánh giá dùng chung.

## 5. Chương trình tự làm gì?

1. Đọc X/y/khóa của train và validation; giữ nguyên thứ tự mẫu.
2. Tạo 3 fold: train tháng 1 → tháng 2; train tháng 1–2 → tháng 3; train tháng 1–3 → tháng 4. Kích thước lần lượt 5.760/6.720, 12.480/7.430, 19.910/7.200.
3. GridSearchCV fit cả pipeline riêng trong từng fold; chọn **MAE trung bình CV thấp nhất**, hòa điểm theo thứ tự grid.
4. Fit lại cấu hình chọn trên train tháng 1–4, dự đoán tháng 5; không học từ nhãn tháng 5.
5. Chặn dự đoán âm về 0 khi chấm, không làm tròn; lưu cả dự đoán thô, pipeline và kết quả.

Đây là dự báo từng giờ: được dùng số lượt của các giờ trước đã kết thúc trong validation. Không phải dự báo một lần toàn tháng khi chưa có lịch sử.

## 6. Đọc kết quả và nhận xét

Kết quả chính ở `Ket_qua/Yellow/<run_id>/` và `Ket_qua/Green/<run_id>/` của thư mục này.

| File | Bạn phải kiểm tra |
|---|---|
| run_manifest.json | `status=completed`, `smoke_only=false`, đúng service/feature_group; `pipeline_reload_matches=true` |
| best_params.json | Tham số chọn và best_cv_MAE; giải thích vì sao chọn |
| cv_results.csv | So mean_cv_MAE, mean_cv_RMSE và std_cv_*; thấp hơn tốt hơn; std phản ánh biến động giữa fold |
| validation_metrics.json | MAE: trung bình số lượt sai tuyệt đối; RMSE: sai số căn bình phương trung bình, nhạy với lệch lớn; cùng đơn vị lượt/mẫu vùng–giờ |
| validation_predictions.parquet | Khóa vùng–giờ, y_true, y_pred_raw, y_pred và lỗi; xem những mẫu lệch lớn |
| baseline_comparison.json | MAE_difference = MAE mô hình − MAE baseline; âm nghĩa là mô hình có lỗi thấp hơn |
| run_configuration.json và Ma_nguon_lan_chay/ | Toàn bộ grid, tham số estimator, phiên bản thư viện, hash và bản sao code thực sự đã chạy; dùng truy vết khi code hiện tại đã đổi |
| pipeline.joblib | Cả tiền xử lý và mô hình đã fit; dùng nạp lại/demo trong môi trường tương thích |

Trong CSV, `mean_test_MAE/RMSE` và `split*_test_*` là **điểm âm trên phần validation của CV**, không phải test tháng 6. Đọc cột `mean_cv_*` đã đổi sang sai số dương; std không đổi dấu.

Baseline cố định `lag_168` trên validation: Yellow MAE **30,768817**, RMSE **48,503046**; Green MAE **2,436828**, RMSE **3,999227**. So trong cùng dịch vụ. Không kết luận Green tốt hơn chỉ vì MAE nhỏ hơn Yellow; quy mô lượt đón khác nhau.

<a id="ket-qua"></a>

## 7. Kết quả và bàn giao V1

### Cách tái lập

Đã chạy cả ba nhóm đặc trưng bằng Python 3.13.5 và các phiên bản trong `requirements.txt` (scikit-learn 1.8.0). Tại thư mục gốc, dùng môi trường đã cài các thư viện này và chạy:

```powershell
python Mo_hinh/04_Random_Forest/train_random_forest.py --service both --feature-group F0
python Mo_hinh/04_Random_Forest/train_random_forest.py --service both --feature-group F_lag
python Mo_hinh/04_Random_Forest/train_random_forest.py --service both --feature-group F1
```

F0 dùng vùng và lịch. F_lag bổ sung bốn biến trễ. F1 thêm trung bình trượt 24 giờ. Cả ba dùng cùng mẫu và cùng 8 cấu hình. Mỗi dịch vụ chọn nhóm và tham số có **MAE trung bình thấp nhất trên 3 fold** trong tháng 1–4. Tháng 5 dùng để đánh giá sau khi chọn.

| Nhóm | Run ID dùng chung cho hai dịch vụ |
|---|---|
| F0 | `20261214T044629Z_3a9834a6` |
| F_lag | `20261214T044629Z_ab8b5f5b` |
| F1 | `20261214T044629Z_6a445135` |

### So sánh các nhóm đặc trưng

Đơn vị là lượt đón trên một vùng trong một giờ. Cột CV ghi trung bình ± độ lệch chuẩn giữa ba fold. Mỗi dòng dùng cấu hình tốt nhất của nhóm đó.

| Dịch vụ | Nhóm | MAE CV | RMSE CV | MAE tháng 5 | RMSE tháng 5 |
|---|---|---:|---:|---:|---:|
| Yellow | Baseline lag_168 | — | — | 30,7688 | 48,5030 |
| Yellow | F0 | 25,2952 ± 0,5685 | 38,5288 ± 1,4062 | 29,5958 | 45,7566 |
| Yellow | F_lag | 22,8045 ± 0,9331 | 34,0175 ± 1,5941 | 23,4007 | 35,2798 |
| Yellow | **F1** | **22,6428 ± 0,9479** | 33,6988 ± 1,5862 | **23,2154** | **35,0522** |
| Green | Baseline lag_168 | — | — | 2,4368 | 3,9992 |
| Green | **F0** | **1,9608 ± 0,1086** | 3,0580 ± 0,2451 | 1,9495 | 3,2383 |
| Green | F_lag | 2,0165 ± 0,0661 | 3,0874 ± 0,0925 | 1,9534 | 3,0165 |
| Green | F1 | 2,0056 ± 0,0614 | 3,0643 ± 0,0835 | **1,9320** | **2,9799** |

### Hai mô hình chọn theo CV

**Yellow — F1.** Chọn 200 cây, `max_depth=None`, `min_samples_leaf=5`. Với cùng độ sâu và số mẫu tối thiểu ở lá, tăng từ 100 lên 200 cây chỉ giảm MAE CV từ 22,6768 xuống 22,6428. Trên tháng 5, thêm các biến trễ giúp giảm MAE 6,1951 lượt so với F0. Trung bình trượt giúp giảm thêm 0,1853 lượt. So với baseline, MAE giảm **7,5534 lượt (24,55%)**, RMSE giảm **13,4508 lượt (27,73%)**.

F1 dự báo thừa trung bình 2,33 lượt. Hai vùng có MAE cao nhất là 132 (34,30) và 138 (28,72). Tính trên tất cả các vùng theo giờ New York, MAE cao nhất lúc 22 giờ (40,51). Sai số đơn lẻ lớn nhất lại xảy ra lúc 0 giờ ngày 01/05 tại vùng 138, với dự báo 202,16 so với 486 lượt thực tế.

**Green — F0.** Chọn 200 cây, `max_depth=None`, `min_samples_leaf=5`. MAE CV của 200 cây (1,96078) gần bằng 100 cây (1,96082). Trên tháng 5, F0 giảm **0,4873 lượt MAE (20,00%)** và **0,7610 lượt RMSE (19,03%)** so với baseline. F0 dự báo thừa trung bình 0,21 lượt. MAE cao nhất ở vùng 74 (3,77), tiếp theo là vùng 75 (3,00). Theo giờ New York, MAE cao nhất lúc 17 giờ (3,33).

F0 chỉ dùng vùng và lịch nên cho cùng dự báo khi các biến này trùng nhau, kể cả khi nhu cầu vừa thay đổi mạnh. Lúc 18 giờ ngày 29/05 tại vùng 74, F0 dự báo 30,48 và F1 dự báo 37,57 trong khi thực tế có 74 lượt. **F1 có kết quả tháng 5 tốt nhất cho Green**, giảm thêm 0,0175 MAE và 0,2584 RMSE so với F0. Tuy nhiên, MAE CV của F1 cao hơn F0 nên giữ F0 theo tiêu chí đã chọn. Khi so sánh các thuật toán trên cùng 9 đặc trưng, dùng dòng F1 của Green.

Cả hai mô hình chọn theo CV có MAE tháng 5 thấp hơn baseline ở từng vùng trong 10 vùng của dịch vụ tương ứng. Các kết quả này chỉ phản ánh dự báo từng giờ trong tháng 5. Chưa đánh giá trên tháng 6.

### Tệp bàn giao

- Yellow dùng `Ket_qua/Yellow/20261214T044629Z_6a445135/` (F1).
- Green dùng `Ket_qua/Green/20261214T044629Z_3a9834a6/` (F0).
- Bảng tổng hợp 6 lượt chạy nằm tại `Ket_qua/tong_hop_20261214T044629Z.csv` trên máy chạy. Các cột `delta_*` lấy sai số mô hình trừ baseline. Các cột `gain_pct_*` là phần trăm giảm sai số so với baseline.

Đã kiểm tra đủ 8 tệp và thư mục `Ma_nguon_lan_chay` của mỗi lượt chạy, nạp lại pipeline và đối chiếu dự đoán với 7.440 mẫu validation cho từng dịch vụ. Khi bàn giao, gửi nguyên thư mục của từng lượt chạy để giữ đúng mô hình, mã nguồn và kết quả.

## 8. Giải thích V1 và xử lý lỗi

**Thuật toán riêng:** Hiểu lấy mẫu bootstrap, huấn luyện nhiều cây và lấy trung bình dự đoán. Phân biệt với một Decision Tree. Cấu hình hiện tại dùng random_state=42, n_jobs=1 và max_features mặc định 1.0; không mô tả là chỉ lấy ngẫu nhiên một phần đặc trưng tại mỗi nút khi đang dùng giá trị này.

**Code cần chỉ được:** `train_random_forest.py` khai báo thuật toán/grid; `../_dung_chung/training.py` chạy CV/refit/lưu; bước 5 `split_data.py` đọc X/y và chỉ số fold, `preprocessing.py` one-hot/scale; bước 6 `evaluation.py` chấm điểm. Không cần đọc lại tài liệu khác để bắt đầu, nhưng cần đọc các đoạn code này để giải thích mã nguồn.

| Tình huống | Cách xử lý |
|---|---|
| ModuleNotFoundError | Cài thư viện thiếu trong đúng môi trường Python đang chạy; kiểm tra `python --version` và `python -m pip --version` |
| Không tìm thấy dữ liệu | Kiểm tra đủ đầu ra bước 5 và giữ Mo_hinh cạnh Chuan_bi_chung; không cần tải lại raw để train |
| Baseline and model input versions differ | Báo người phụ trách phần chung để đồng bộ bước 5–6; không bỏ kiểm tra hash |
| Chạy chậm/hết RAM | Chạy riêng từng dịch vụ; giữ n_jobs=1; thu nhỏ grid có ghi nhận, không tự cắt/shuffle dữ liệu |
| status=failed hoặc traceback | Không dùng kết quả dở; đọc lỗi, sửa rồi chạy lại tạo run_id mới |

**Giữ nguyên các cấu hình đã chọn trước khi chấm tháng 6.** Để đối chiếu V1 trên F1 với các thuật toán khác, xem [bảng so sánh validation](../So_sanh_co_ban/README.md).
