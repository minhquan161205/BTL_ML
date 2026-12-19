# Ridge Regression

**Ridge độc lập với phần Linear:** không import, nạp lớp hoặc kiểm tra hash từ thư mục `01_Linear_Regression`. Tiền xử lý/chia tập/scorer vẫn dùng phần chuẩn bị chung của nhóm.

Phương pháp, lý thuyết và toàn bộ kết quả nằm trong **[KET_QUA_THUC_NGHIEM.md](KET_QUA_THUC_NGHIEM.md)**.

- `train_ridge_experiments.py`: chứa lớp `RidgeInteractions` tạo tương tác, chạy CV tháng 1–4 và tìm alpha coarse/fine cho F1/F2 và base/interaction.
- `train_ridge_regression.py`: lấy ứng viên CV tốt nhất trong từng bộ, refit trên tháng 1–4, chọn bộ bằng MAE tháng 5; có kết quả rồi thì kiểm chứng và dùng lại, không fit.
- `ridge_experiments.json`: các bộ, cách biểu diễn và dải tìm alpha.
- `evaluate_ridge.py`: nạp hai pipeline đã chọn, chấm tháng 6, tổng hợp lỗi; `--plots` gọi bộ vẽ chung; không fit. Chạy lại chỉ kiểm chứng và dùng kết quả cũ.
- `plot_ridge.py`: bộ vẽ duy nhất, tạo 5 hình từ kết quả đã khóa: MAE validation, MAE test so baseline, dự báo 48 giờ; bổ sung đường chọn alpha và MAE theo giờ.
- `Ket_qua/`: 21 file kết quả, không có thư mục run, snapshot hay ZIP lịch sử.

```text
Ket_qua/
├── cv.csv
├── cv_folds.csv
├── validation.csv
├── test.csv        # Ridge và baseline lag_168, hai dịch vụ
├── loi.csv         # Lỗi test theo giờ, vùng, mức nhu cầu
├── cau_hinh.json
├── mo_hinh/       # yellow_F1.joblib, green_F1.joblib, ... F2
├── du_doan/       # Bốn validation và yellow_test/green_test.parquet
└── Bieu_do/       # Năm PNG, mỗi hình hai ô Yellow/Green
```

`cau_hinh.json` giữ cấu hình từng case, hash nguồn/artifact, trạng thái, run_id gốc, kiểm chứng và `validation.selected_models`. Hai mô hình cuối là F2 + interaction: Yellow alpha3, Green alpha1. Khối `test` ghi riêng lần chấm June và biểu đồ; biên nhận thu gọn ghi rõ nguồn và các artifact còn giữ. Đường dẫn artifact tương đối với Ket_qua.

Chạy từ gốc BTL_ML:

```powershell
# Kiểm chứng bốn kết quả hiện có, không fit
python Mo_hinh/02_Ridge_Regression/train_ridge_regression.py --service both

# Kiểm chứng kết quả tháng 6, không fit
python Mo_hinh/02_Ridge_Regression/evaluate_ridge.py

# Kiểm chứng và dùng lại năm hình báo cáo, không ghi đè
python Mo_hinh/02_Ridge_Regression/plot_ridge.py

# Chỉ khi chủ động cập nhật cách vẽ: kiểm chứng hình cũ rồi thay năm PNG
python Mo_hinh/02_Ridge_Regression/plot_ridge.py --refresh

# Smoke chỉ dùng train, lưu tạm rồi tự dọn
python Mo_hinh/02_Ridge_Regression/train_ridge_experiments.py --matrix --smoke --service both
```

Chỉ khi muốn làm một thí nghiệm mới, chọn thư mục đích chưa tồn tại:

```powershell
python Mo_hinh/02_Ridge_Regression/train_ridge_experiments.py --matrix --service both --output <thu_muc_moi>
python Mo_hinh/02_Ridge_Regression/train_ridge_regression.py --service both --results <thu_muc_moi>
```

CV mới tự tính coarse/fine, từ chối ghi đè output đã có. Có thể thay `--matrix` bằng `--feature-group F2 --representation interaction`. Bộ validation/test bị sửa hoặc chưa hoàn tất sẽ bị từ chối, không âm thầm fit lại. Runner dùng loader/preprocessing/scorer chung; `RidgeInteractions` nằm ngay trong mã Ridge. Các mô hình đã lưu dùng lớp này nên không cần code phần 1 để nạp/dự đoán. Khi chưa có hình, chạy `plot_ridge.py` để tạo; khi mã vẽ thay đổi, cần `--refresh`. Tùy chọn này không bỏ qua kiểm chứng mô hình, dữ liệu, điểm và hash PNG cũ. Hash mã vẽ và quy tắc chọn ví dụ nằm trong `test.figures`.

Môi trường artifact đã kiểm chứng: numpy2.3.4, pandas2.3.3, scikit-learn1.7.2, scipy1.16.2, pyarrow23.0.1, joblib1.5.2, threadpoolctl3.6.0; biểu đồ dùng matplotlib3.9.2. `requirements.txt` chung hiện ghim một số phiên bản khác: khi nạp artifact cũ cần đối chiếu phiên bản trong `cau_hinh.json`, không tự nâng môi trường theo file chung.

Đã chấm đủ 7.200 mẫu test tháng 6 mỗi dịch vụ, dùng mô hình học tháng 1–4 và chọn bằng tháng 5; không refit tháng 5 hay chỉnh alpha sau test. MAE/RMSE: Yellow **21.306289/31.494187**, Green **1.823972/2.778131**. So baseline lag_168 cùng test, MAE giảm **37.39%/26.72%**. Chỉ đối chiếu Linear trên tháng 5 vì thiếu artifact test gốc của phần trước.

Phương pháp chấm, phân tích lỗi, cách đọc năm hình và giới hạn kết quả ở mục 8 của file kết quả chung. `Ket_qua/` hiện chưa được Git theo dõi; khi bàn giao pipeline đã fit cần kèm cả thư mục này. Không giữ bản sao mã nguồn/run lịch sử; metadata chỉ lưu hash và thông tin xuất xứ.

Bốn pipeline cũ đã được chuyển sang lớp tương tác của Ridge, giữ nguyên preprocessing và hệ số đã học; không huấn luyện lại. CV, alpha, toàn bộ dự đoán, điểm và 5 PNG giữ nguyên. `independence_revision` trong metadata ghi hash trước/sau và kiểm chứng chuyển đổi. Hash mã Python chuẩn hóa CRLF về LF để không lỗi chỉ vì xuống dòng khi pull; hash artifact vẫn kiểm tra từng byte. Bảng Linear chỉ là tham chiếu tĩnh trong báo cáo, không phải đầu vào chạy Ridge.
