# Tổng hợp thử nghiệm mô hình — 22/12/2026

**Phạm vi:** 45 cấu hình đã thực thi, không phải mọi mô hình ML hiện có. Chọn một cấu hình chung theo tháng 5; trọng số học riêng cho Yellow và Green. Bốn mô hình chính chưa bị thay đổi.

**Ứng viên đứng đầu theo tháng 5:** `RF_plus_Chronos-3 Mini_w0.5`. Xem `ranking_by_May.csv` để có toàn bộ thứ hạng.

9 cấu hình offline: 54 CV fits + 18 refits train. 12 cấu hình thư viện chính thức: 72 CV fits + 24 refits train. Chronos-3 Mini: 6 cấu hình zero-shot, không fit. Tổng 126 CV fits, 42 refits train và 12 lượt đánh giá May của Chronos. Nếu có nhánh blend, thêm 18 tổ hợp hai mô hình với trọng số chung được chọn bằng May, không fit lại. Blend là kỹ thuật kết hợp đã phổ biến, không phải một kiến trúc mới năm 2026.

GBDT/TabM học trên tháng 1–4, ba fold thời gian trong train; không early stopping bằng May, không refit May. Dự đoán rolling một giờ bằng lịch sử đã quan sát. Chọn cấu hình chung theo trung bình MAE chuẩn hóa với lag_168 trên May. Chỉ những đại diện đã khóa của mỗi họ được chấm June.

## Kết quả tháng 6

| Mô hình | Yellow MAE | Yellow RMSE | Green MAE | Green RMSE |
|---|---:|---:|---:|---:|
| Seasonal_BatchEnsemble_MLP | 19.930046 | 30.045190 | 1.750622 | 2.719448 |
| lag_168 | 34.031944 | 52.665786 | 2.489028 | 4.207714 |
| Random Forest V2 | 19.753303 | 29.890339 | 1.738495 | 2.700882 |
| Ridge F2 | 21.306289 | 31.494187 | 1.823972 | 2.778131 |
| Decision Tree R2 | 22.985156 | 34.457104 | 1.894822 | 2.994844 |
| TabM_official_seasonal | 19.818860 | 29.990005 | 1.741071 | 2.683993 |
| CatBoost_seasonal_sqrt | 19.705047 | 29.924422 | 1.732737 | 2.670870 |
| LightGBM_seasonal_MAE | 19.870070 | 30.195116 | 1.746367 | 2.719792 |
| XGBoost_seasonal_sqrt | 19.946248 | 30.231168 | 1.748629 | 2.711110 |
| Chronos-3 Mini | 19.818569 | 29.820609 | 1.727504 | 2.686420 |
| RF_plus_Chronos-3 Mini_w0.5 | 19.228467 | 29.110660 | 1.703480 | 2.640307 |

## Cách diễn giải và giới hạn

- Thứ hạng chọn mô hình dựa trên May. Không thay cấu hình hoặc tìm tiếp tham số từ điểm June.
- TabM vòng này là package chính thức `tabm==0.0.3`; khác bản BatchEnsemble tự triển khai ở vòng trước. Đây là những cấu hình đã thử, không phải tái lập toàn bộ bài báo hoặc tối ưu mọi siêu tham số.
- Tên thư viện mới nhất không làm thuật toán GBDT trở thành công trình mới năm 2026. Các foundation model lớn chưa chạy được không có điểm trong bảng.
- Chronos có NYC TLC/Taxi trong nguồn pretraining công bố; chưa xác minh trùng đúng năm 2023. Không chứng nhận zero-shot hoàn toàn sạch trùng dữ liệu.
- Dải q0.1/q0.9 của Chronos chỉ là phân vị; xem độ bao phủ thực nghiệm, không gọi là khoảng tin cậy đã hiệu chuẩn.
- June đã được xem ở các vòng trước; toàn bộ chuỗi nghiên cứu có hạn chế do sử dụng lặp lại test. Không gọi đây là holdout hoàn toàn chưa từng nhìn thấy.
- Chưa chạy nhiều seed hoặc kiểm định độ khác biệt; chênh lệch nhỏ không tự chứng minh ý nghĩa thống kê.
- Linear June chỉ có PNG trong repo, thiếu checkpoint và số liệu chính xác máy đọc được; không chép số từ hình vào bảng này.
- Playwright SKILL.md đã đọc nhưng MCP server không có tool khả dụng. Không tự chuyển sang bộ điều khiển khác sau yêu cầu dùng Playwright.

## Tệp bằng chứng

`all_validation.csv`, `ranking_by_May.csv`, `test_comparison.csv`, `selection.json`, `verification.json`, hai biểu đồ PNG/SVG; checkpoint và dự đoán gốc ở các thư mục Ket_qua của phần 05, 06, 07.

Kiểm chứng không fit: `python -B -X utf8 Mo_hinh/07_Strong_Models/verify_and_summarize.py`.

Nguồn và phiên bản thư viện: `../download_manifest.json`, `../requirements_experiment.txt`, cùng manifest của từng lượt.

## Độ bất định của chênh lệch với RF V2

Bootstrap ghép cặp theo block 7 ngày, 2.000 lần lấy mẫu từ 30 ngày June, cùng block cho hai dịch vụ. Đây là phân tích thăm dò trên tháng đã được xem nhiều lần, không thay thế holdout mới.

| Dữ liệu | Giảm MAE (%) | Khoảng bootstrap 95% (%) |
|---|---:|---:|
| yellow | 2.657 | [2.143; 3.329] |
| green | 2.014 | [1.074; 3.256] |

Không dùng bootstrap hoặc điểm June để chọn lại trọng số/cấu hình.
