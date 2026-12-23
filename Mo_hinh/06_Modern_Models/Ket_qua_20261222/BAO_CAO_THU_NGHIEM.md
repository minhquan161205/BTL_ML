# Thử nghiệm mô hình bổ sung — 22/12/2026

**Kết quả:** ứng viên mới chọn bằng tháng 5 là Seasonal BatchEnsemble-MLP. Điểm tháng 6 chưa vượt RF V2 hiện có. Giữ các mô hình chính nguyên trạng.

Đây là so sánh chín cấu hình thực sự chạy được offline, không phải kết luận mô hình nào tốt nhất toàn bộ ML hiện đại. Chronos-3 Mini, TabPFN-3.5, Mitra-v2 chưa chạy được vì thiếu package/checkpoint và lỗi DNS.

## Giao thức

- Hai dataset riêng; train Jan–Apr, ba fold mở rộng bên trong train; May chọn một cấu hình chung; June chỉ đánh giá ứng viên đã khóa.
- Chín cấu hình, 54 CV fits + 18 fits trên toàn bộ train. Không refit tháng 5, không early stopping trên validation/test.
- Tám cấu hình Histogram GBDT (thuật toán đã phổ biến), một custom BatchEnsemble-MLP lấy ý tưởng efficient ensembling từ TabM (ICLR 2025). Không gọi đây là bản TabM chính thức.
- Các bản seasonal dùng lại nguyên hàm tạo ngữ cảnh của RF V2 với pool=.5, days=112, smooth=.1 chung. Đây không phải cải tiến lõi Decision Tree của thành viên 3.
- Neural: hai lớp ẩn 64, bốn thành viên chia sẻ trọng số, AdamW, 40 epochs cố định, seed42. StandardScaler chỉ fit trong train/fold-train. Shuffle minibatch chỉ trong train, không xáo trộn cách chia thời gian.
- Chấm MAE/RMSE cùng quy tắc chặn âm, không làm tròn. BatchEnsemble giải mã từ trung bình dự đoán phần dư trên thang căn.
- Tiêu chí chọn là trung bình MAE May chuẩn hóa theo baseline lag_168 của mỗi dataset. Không chọn mô hình theo June.

## Tất cả cấu hình — MAE validation tháng 5

| Cấu hình | Yellow MAE | Green MAE |
|---|---:|---:|
| HGB_F1_sqrt | 21.412282 | 1.850262 |
| HGB_F1_MAE | 21.791014 | 1.893524 |
| HGB_F1_Poisson | 21.388587 | 1.861352 |
| SeasonalHGB_sqrt_shallow | 19.492084 | 1.780346 |
| SeasonalHGB_sqrt_deep | 19.580487 | 1.796850 |
| SeasonalHGB_sqrt_MAE | 19.553111 | 1.779096 |
| SeasonalHGB_weighted_MAE | 19.728783 | 1.866544 |
| SeasonalHGB_count_MAE | 19.605469 | 1.786998 |
| Seasonal_BatchEnsemble_MLP | 19.241922 | 1.787585 |

## Đánh giá tháng 6 sau khi khóa ứng viên

| Mô hình | Yellow MAE | Yellow RMSE | Green MAE | Green RMSE |
|---|---:|---:|---:|---:|
| Seasonal_BatchEnsemble_MLP | 19.930046 | 30.045190 | 1.750622 | 2.719448 |
| Random Forest V2 | 19.753303 | 29.890339 | 1.738495 | 2.700882 |
| Ridge F2 | 21.306289 | 31.494187 | 1.823972 | 2.778131 |
| Decision Tree R2 | 22.985156 | 34.457104 | 1.894822 | 2.994844 |
| lag_168 | 34.031944 | 52.665786 | 2.489028 | 4.207714 |

Bản neural giảm MAE May 1,045% trên Yellow so RF V2, nhưng tăng 0,055% trên Green. Trên June, MAE tăng 0,895% Yellow và 0,698% Green; chưa chứng minh cải thiện khái quát hóa. Không thử tiếp cấu hình dựa vào các điểm June này.

Checkpoint neural nén khoảng 0,67 MB Yellow và 0,52 MB Green, bao gồm lịch sử. Kích thước là lợi ích khác với độ chính xác; không suy ra chắc chắn chạy nhanh hơn RF trên mọi máy.

## Giới hạn

- Chưa thử các foundation model mới nhất; chưa thể chọn người thắng trong nhóm đó. Không có điểm giả cho mô hình chưa chạy.
- Không có nhiều seed, khoảng tin cậy hoặc bootstrap; không diễn giải chênh lệch nhỏ là có ý nghĩa thống kê.
- Linear June không có checkpoint/bảng điểm máy đọc được trong repo; không chép số từ ảnh vào bảng so sánh này.
- June của Decision Tree đã từng được xem trong phát triển trước đó. Đây là hạn chế của so sánh hệ thống hiện tại.
- Mỗi mô hình seasonal cần đủ lịch sử liên tục từ cuối train. Muốn chấm June, truyền cả May và June rồi lấy riêng kết quả June.

## Tệp và tái lập

`../modern_models.py` chứa learner; `../run_benchmark.py` chạy tìm kiếm; `../verify_results.py` nạp lại để kiểm chứng không fit.
`cv_results.csv`, `validation_results.csv`, `joint_selection.csv`, `selected_configuration.json`, `comparison_full.csv`, `improvements.csv`, `models/`, `predictions/`, `manifest.json`, `verification.json` giữ kết quả và bằng chứng.

```powershell
python -B -X utf8 Mo_hinh/06_Modern_Models/verify_results.py
# Muốn thí nghiệm lại, chỉ định output mới chưa tồn tại:
python -B -X utf8 Mo_hinh/06_Modern_Models/run_benchmark.py --output outputs/modern_models_new_run
```

## Nguồn phương pháp

- https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html
- https://proceedings.iclr.cc/paper_files/paper/2025/hash/c1ba41c694834aeef91ae161711d4939-Abstract-Conference.html
- Danh sách ứng viên mới chưa chạy và nguồn chính thức: `../research.json`.
