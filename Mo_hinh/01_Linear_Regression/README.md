# Linear Regression — công việc của thành viên phụ trách

## 1. Bạn cần hoàn thành gì?

Huấn luyện **Linear Regression riêng cho Yellow và Green**, thử tham số bằng CV, đánh giá validation, so baseline và bàn giao đủ code/kết quả/nhận xét. Không làm lại bước 1–6. Chưa chấm test tháng 6.

File bạn chỉnh và chạy: **`train_linear_regression.py`** trong thư mục này. Khung đã chạy thử thành công; kết quả chính cần bạn chạy và phân tích.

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
| Test — để sau | Tháng 6/2023, 7.200 mẫu mỗi bộ; script này không đọc |
| Phạm vi | 10 vùng riêng mỗi dịch vụ; hai bộ cùng schema nhưng khác số lượt và có thể khác vùng |

X mặc định **F1 gồm 9 cột**:

| Đặc trưng | Ý nghĩa |
|---|---|
| zone_id | Mã vùng; là danh mục, không coi là khoảng cách số học |
| hour, day_of_week, is_weekend | Giờ 0–23; thứ 0=thứ Hai đến 6=Chủ nhật; cờ cuối tuần |
| lag_1, lag_2, lag_24, lag_168 | Số lượt của vùng cách thời điểm dự báo 1, 2, 24, 168 giờ đã trôi qua |
| rolling_mean_24 | Trung bình số lượt của 24 giờ trước; không chứa giờ đang dự báo |

Nhãn **y = pickup_count**. Không đưa nhãn, timestamp hoặc cờ quản lý vào X. Tiền xử lý: One-hot 4 cột phân loại, StandardScaler cho 5 cột số. Tiền xử lý chỉ fit trên train của mỗi fold.

## 3. Chạy theo thứ tự

Mở terminal tại **BTL**, không phải bên trong thư mục thuật toán. Dùng môi trường có pandas, numpy, pyarrow, scikit-learn, scipy, joblib, threadpoolctl, tzdata. Phiên bản đã kiểm chứng nằm trong `requirements.txt`; chưa kiểm chứng cài mới trên Colab.

**A. Thử luồng trước:**

```powershell
python Mo_hinh/01_Linear_Regression/train_linear_regression.py --smoke --service yellow
```

Cần thấy `PASS`; kết quả nằm trong `Thu_chay/Yellow/<run_id>/`. Smoke vẫn dùng dữ liệu thật nhưng chỉ một cấu hình nhỏ; không lấy điểm này làm kết quả chính.

**B. Đọc cấu hình ở mục 4, rồi chạy chính:**

```powershell
python Mo_hinh/01_Linear_Regression/train_linear_regression.py --service both
```

Muốn chạy riêng, thay `both` bằng `yellow` hoặc `green`. Không cần tự viết vòng lặp CV hay tự fit scaler. Mỗi lần chạy tạo run_id mới, không ghi đè lần trước.

## 4. Bạn sửa gì trong code?

- `ESTIMATOR`: đối tượng thuật toán. Giữ đúng mô hình hồi quy được giao.
- `PARAM_GRID`: tham số cho thí nghiệm chính. Tiền tố `model__` chỉ bước model trong Pipeline.
- `SMOKE_GRID`: cấu hình thử luồng; không dùng để thay thế tìm tham số chính.
- Không tự sửa `_dung_chung/training.py`, schema, chia tập hoặc cách tính điểm riêng cho mô hình mình; nếu cần đổi, thống nhất với nhóm.

| Tham số hiện có | Giá trị thử | Cần hiểu |
|---|---|---|
| `fit_intercept` | `[True, False]` | Có/không ước lượng hệ số chặn; thử hai cấu hình, không mặc định True luôn tốt hơn. |

Grid hiện tại có **2 cấu hình**. Mỗi bộ chạy **6 lượt fit CV + 1 lượt refit** trên toàn bộ train. Đây là grid khởi đầu, chưa phải tham số tối ưu đã chốt.

**Việc tiếp theo của bạn:** Không cần cố tạo nhiều siêu tham số cho Linear. Hoàn thành hai cấu hình hiện có; nếu làm thêm, so nhóm đặc trưng F0/F_lag/F1 và giải thích ảnh hưởng của lịch sử.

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

## 7. Làm thêm và bàn giao

Nếu nhóm triển khai so sánh đặc trưng, chạy thêm cùng grid:

```powershell
python Mo_hinh/01_Linear_Regression/train_linear_regression.py --service both --feature-group F0
python Mo_hinh/01_Linear_Regression/train_linear_regression.py --service both --feature-group F_lag
```

F0 chỉ 4 biến lịch/vùng; F_lag thêm 4 lag; F1 thêm rolling. Cùng các mẫu đã đủ lịch sử, không tự chia lại dữ liệu. Đây là thí nghiệm bổ sung, không tự suy ra đã đáp ứng toàn bộ yêu cầu điểm cộng của môn.

Bàn giao **một run_id chính cho Yellow, một cho Green**, toàn bộ 8 file và thư mục Ma_nguon_lan_chay trong mỗi run, code đã dùng và nhận xét. Mỗi run tự lưu code/cấu hình; giữ nguyên cả thư mục run và các lần thử để truy vết. Không gộp pipeline của lần này với điểm lần khác.

Điền nhận xét ngay cuối README này:

| Nội dung | Yellow | Green |
|---|---|---|
| Run_id và nhóm đặc trưng chọn | Chưa chạy chính | Chưa chạy chính |
| Tham số tốt nhất, MAE CV | Chưa có | Chưa có |
| MAE/RMSE validation | Chưa có | Chưa có |
| Tốt hơn baseline không? Chênh bao nhiêu? | Chưa có | Chưa có |
| Đã thử thêm gì, vì sao giữ/bỏ? | Chưa có | Chưa có |
| Lỗi lớn thường ở vùng/giờ nào, giới hạn gì? | Chưa có | Chưa có |

## 8. Cần hiểu để bảo vệ; xử lý lỗi

**Thuật toán riêng:** Hiểu công thức dự đoán tuyến tính, hệ số và intercept, tối thiểu tổng bình phương sai số. MAE dùng chọn cấu hình khác với loss huấn luyện. One-hot đầy đủ cùng intercept và is_weekend/day_of_week có phụ thuộc tuyến tính: không diễn giải hệ số riêng lẻ như nghiệm duy nhất hoặc quan hệ nhân quả.

**Code cần chỉ được:** `train_linear_regression.py` khai báo thuật toán/grid; `../_dung_chung/training.py` chạy CV/refit/lưu; bước 5 `split_data.py` đọc X/y và chỉ số fold, `preprocessing.py` one-hot/scale; bước 6 `evaluation.py` chấm điểm. Không cần đọc lại tài liệu khác để bắt đầu, nhưng cần đọc các đoạn code này để giải thích mã nguồn.

| Tình huống | Cách xử lý |
|---|---|
| ModuleNotFoundError | Cài thư viện thiếu trong đúng môi trường Python đang chạy; kiểm tra `python --version` và `python -m pip --version` |
| Không tìm thấy dữ liệu | Kiểm tra đủ đầu ra bước 5 và giữ Mo_hinh cạnh Chuan_bi_chung; không cần tải lại raw để train |
| Baseline and model input versions differ | Báo người phụ trách phần chung để đồng bộ bước 5–6; không bỏ kiểm tra hash |
| Chạy chậm/hết RAM | Chạy riêng từng dịch vụ; giữ n_jobs=1; thu nhỏ grid có ghi nhận, không tự cắt/shuffle dữ liệu |
| status=failed hoặc traceback | Không dùng kết quả dở; đọc lỗi, sửa rồi chạy lại tạo run_id mới |

**Chưa mở/chấm test. Không scale trước CV, thêm y vào X hoặc chỉnh dữ liệu riêng để tăng điểm.** Việc tổng hợp mô hình và chấm test cuối thực hiện sau khi nhóm chốt phương án.
