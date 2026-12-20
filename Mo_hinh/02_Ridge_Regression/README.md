# Ridge Regression

Phương pháp, lý thuyết, kết quả và cách đọc biểu đồ nằm trong **[KET_QUA_THUC_NGHIEM.md](KET_QUA_THUC_NGHIEM.md)**.

Ridge độc lập với mã Linear; chỉ dùng chung dữ liệu, tiền xử lý, fold thời gian và bộ chấm của nhóm.

Luồng bài làm:

1. CV ba fold mở rộng trong tháng 1–4 chọn alpha và biểu diễn cho từng bộ F1/F2.
2. Fit bốn ứng viên trên toàn bộ train, dùng tháng 5 chọn F2 cho Yellow và Green.
3. Chấm hai mô hình F2 đã chọn trên tháng 6, so với baseline lag_168 và phân tích lỗi.
4. Bổ sung trên F2: đối chiếu OLS–Ridge cùng biểu diễn, độ nhạy hệ số và phần dư test đã lưu.

| File | Phần lõi |
|---|---|
| `train_ridge_experiments.py` | Tạo tương tác/pipeline, tìm alpha coarse/fine bằng CV; chứa hàm đọc dữ liệu và lưu JSON/CSV dùng chung |
| `train_ridge_regression.py` | Chọn ứng viên từ CV, fit bốn mô hình, chấm và chọn bằng tháng 5 |
| `evaluate_ridge.py` | Nạp hai mô hình đã chọn, dự đoán tháng 6 và tổng hợp lỗi; không fit |
| `analyze_ridge.py` | Đối chiếu OLS–Ridge trên F2/base và tương tác chung; độ nhạy hệ số, phần dư |
| `plot_ridge.py` | Vẽ tám biểu đồ báo cáo |

`ridge_experiments.json` chứa dải alpha và các cấu hình thử. Đọc code theo thứ tự `run_case` → `fit_candidate` → `predict_case` → `run_analysis`. Các hàm `read_json`, `write_json`, `write_tables` chỉ đọc/ghi file; `load_results` đọc cấu hình và kiểm tra bước đã hoàn tất.

Kết quả giữ trong một thư mục:

```text
Ket_qua/
├── cv.csv, cv_folds.csv
├── validation.csv, test.csv, loi.csv
├── cau_hinh.json, chan_doan.json
├── mo_hinh/       # Bốn pipeline Yellow/Green × F1/F2
├── du_doan/       # Bốn validation và hai test parquet
└── Bieu_do/       # Tám PNG
```

Dùng **scikit-learn 1.8.0**, cùng phiên bản trong `requirements.txt` chung và bốn checkpoint. Nếu máy đã có các thư viện còn lại, cập nhật bằng `python -m pip install scikit-learn==1.8.0`. Máy mới cài `python -m pip install -r requirements.txt`.

Chạy từ gốc `BTL_ML`; khi có kết quả thì đọc lại, không fit lại:

```powershell
python Mo_hinh/02_Ridge_Regression/train_ridge_regression.py --service both
python Mo_hinh/02_Ridge_Regression/evaluate_ridge.py --plots
python Mo_hinh/02_Ridge_Regression/analyze_ridge.py
```

Vẽ lại năm hình chính: `python Mo_hinh/02_Ridge_Regression/plot_ridge.py --refresh`. Mặc định giữ hình đã có. Ba hình bổ sung được vẽ bằng `draw_diagnostics` khi chạy phân tích mới.

Chạy thí nghiệm mới vào thư mục chưa tồn tại:

```powershell
python Mo_hinh/02_Ridge_Regression/train_ridge_experiments.py --matrix --service both --output <thu_muc_moi>
python Mo_hinh/02_Ridge_Regression/train_ridge_regression.py --service both --results <thu_muc_moi>
```

Kiểm tra chạy nhanh chỉ dùng train: `python Mo_hinh/02_Ridge_Regression/train_ridge_experiments.py --matrix --smoke --service both`. Đầu ra tạm tự dọn và không được dùng làm kết quả chính.

Code hiện giữ phần lõi của các thí nghiệm; đã bỏ hash, biên nhận nhiều tầng và đối chiếu lại toàn bộ kết quả. Còn kiểm tra tháng/dịch vụ, fold trong train, nhãn F1/F2 trên May, dữ liệu cần cho thống kê phần dư và trạng thái hoàn tất. Bước CV/validation/test ghi `running`, tính và lưu xong mới ghi `completed`; kết quả chưa hoàn tất cần chạy lại vào thư mục mới.

Bộ 25 file kết quả đã chạy lại bằng scikit-learn **1.8.0**: đủ CV, bốn mô hình, validation, test và phân tích bổ sung. JSON ghi `scikit_learn_version`; không còn các hash/biên nhận cũ. Runner không tự phát hiện file bị sửa. Khi thay dữ liệu, đặc trưng hoặc cách học, hãy chạy vào thư mục mới để tránh dùng nhầm kết quả cũ.

Hai mô hình cuối là F2 + interaction: Yellow alpha3, Green alpha1. MAE/RMSE test: **21.306289/31.494187** và **1.823972/2.778131**. Phần bổ sung dùng F2/base 65 cột và tương tác chung 982 cột, không thay thế mô hình cuối hoặc chọn lại bằng test.

Môi trường tạo kết quả: Python3.12.6, numpy2.3.4, pandas2.3.3, scikit-learn1.8.0, scipy1.16.2, pyarrow23.0.1, joblib1.5.2, threadpoolctl3.6.0, matplotlib3.9.2. Khi bàn giao cần commit cả mã Ridge và toàn bộ `Ket_qua/`, gồm cả file mới chưa được Git theo dõi. Không dùng lại checkpoint 1.7.2 từ bản cũ với môi trường 1.8.0.

Đã kiểm tra thêm bản sao bàn giao dùng xuống dòng LF trong môi trường sạch cài đúng `requirements.txt` chung (numpy2.4.2, scipy1.17.1, joblib1.5.3, matplotlib3.11.2, scikit-learn1.8.0): bốn lệnh chính, bốn checkpoint, sáu bảng dự đoán và tám hình đều chạy được. Bộ 47 kiểm thử có sẵn của nhóm cũng đạt trên scikit-learn1.8.0; không lưu thêm file test tạm.
