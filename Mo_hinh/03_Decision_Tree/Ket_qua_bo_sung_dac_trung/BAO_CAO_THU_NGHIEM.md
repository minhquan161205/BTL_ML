# Thử nghiệm lịch và thời tiết cho Decision Tree R2

Giữ nguyên bản F1 chính, siêu tham số, học phần dư và co lá. Chỉ thay nhóm đầu vào, dùng một cây CART.
Nguồn hiện có đã đủ: F2 có 36.230 dòng vùng–giờ từ Jan–May cho mỗi dịch vụ, bao gồm lịch sử trước mẫu train đầu tiên. Không tải thêm hoặc giả tạo lại CSV gốc.
Hai CSV nguồn thời tiết/tọa độ vẫn thiếu. Cache context trong data/ được trích từ Parquet F2 đã xử lý, không phải bản gốc mới được tải về.

| Dataset | Bản | Số đặc trưng gốc | CV MAE | CV thay đổi | MAE tháng 5 | MAE thay đổi | RMSE tháng 5 |
|---|---|---:|---:|---:|---:|---:|---:|
| yellow | F1 gốc | 9 | 21.817202 | +0.00% | 22.616167 | +0.00% | 34.171299 |
| yellow | + Mưa giờ trước | 10 | 21.825015 | +0.04% | 22.640986 | +0.11% | 34.204611 |
| yellow | + Mưa, nhiệt độ giờ trước | 11 | 21.900364 | +0.38% | 22.666028 | +0.22% | 34.213103 |
| yellow | + Ngày lễ, cao điểm | 11 | 21.809864 | -0.03% | 22.525906 | -0.40% | 33.980992 |
| yellow | + Lịch và mưa, nhiệt độ giờ trước | 13 | 21.835554 | +0.08% | 22.584570 | -0.14% | 34.070313 |
| yellow | + Mưa, nhiệt độ, gió giờ trước | 12 | 21.970175 | +0.70% | 22.710453 | +0.42% | 34.270092 |
| yellow | Đối chứng: mưa giờ đích | 10 | 21.814682 | -0.01% | 22.621373 | +0.02% | 34.155472 |
| yellow | Đối chứng: mưa, nhiệt độ giờ đích | 11 | 21.845428 | +0.13% | 22.665402 | +0.22% | 34.172894 |
| green | F1 gốc | 9 | 2.002671 | +0.00% | 1.939493 | +0.00% | 3.065242 |
| green | + Mưa giờ trước | 10 | 2.002789 | +0.01% | 1.939493 | +0.00% | 3.065242 |
| green | + Mưa, nhiệt độ giờ trước | 11 | 2.004442 | +0.09% | 1.940707 | +0.06% | 3.069628 |
| green | + Ngày lễ, cao điểm | 11 | 1.991929 | -0.54% | 1.939746 | +0.01% | 3.064167 |
| green | + Lịch và mưa, nhiệt độ giờ trước | 13 | 1.996816 | -0.29% | 1.940658 | +0.06% | 3.068857 |
| green | + Mưa, nhiệt độ, gió giờ trước | 12 | 2.005558 | +0.14% | 1.941339 | +0.10% | 3.070712 |
| green | Đối chứng: mưa giờ đích | 10 | 2.002806 | +0.01% | 1.939493 | +0.00% | 3.065242 |
| green | Đối chứng: mưa, nhiệt độ giờ đích | 11 | 2.004866 | +0.11% | 1.941719 | +0.11% | 3.071584 |

Thay đổi âm là tốt hơn F1 gốc; thay đổi dương là kém hơn. CV là trung bình đều của ba fold, không phải điểm trên toàn bộ train.

## So sánh chung hai dataset

Lấy trung bình đều phần trăm thay đổi MAE so với F1 của từng dataset để hai quy mô nhu cầu có trọng số ngang nhau. Báo riêng CV và tháng 5. X/Y không dùng để khuyến nghị triển khai.

| Bản | Chẩn đoán có điều kiện | CV MAE thay đổi chung | Tháng 5 MAE thay đổi chung |
|---|---|---:|---:|
| + Ngày lễ, cao điểm | False | -0.29% | -0.19% |
| + Lịch và mưa, nhiệt độ giờ trước | False | -0.10% | -0.04% |
| F1 gốc | False | +0.00% | +0.00% |
| + Mưa giờ trước | False | +0.02% | +0.05% |
| + Mưa, nhiệt độ giờ trước | False | +0.23% | +0.14% |
| + Mưa, nhiệt độ, gió giờ trước | False | +0.42% | +0.26% |
| Đối chứng: mưa giờ đích | True | -0.00% | +0.01% |
| Đối chứng: mưa, nhiệt độ giờ đích | True | +0.12% | +0.17% |

## Điều kiện và giới hạn

- Mưa dùng precipitation đã lưu (tổng giáng thủy), không khẳng định là phép đo rain-only. Nhiệt độ có thể âm và được giữ nguyên.
- Lag1 là giờ thực đã qua của cùng vùng/dịch vụ, tính trên lưới liên tục có timezone; không làm mất mẫu đầu train. Trước các mẫu CV, chỉ dùng dữ liệu quá khứ.
- Lịch ngày lễ/cao điểm là cột đã có trong F2, biết trước thời điểm dự báo. Không chọn lịch bằng test.
- Dữ liệu thời tiết lịch sử có thể được tái phân tích/sửa sau; thiếu CSV gốc nên chưa xác minh được phiên bản và độ trễ công bố. Lag1 là giả định thông tin quá khứ, không phải chứng nhận dữ liệu vận hành thật.
- X/Y dùng thời tiết cùng giờ đích đã lưu, giả định sẵn có. Đây không phải thử nghiệm với dự báo thời tiết có thời điểm phát hành đã kiểm chứng; chỉ là đối chứng có điều kiện.
- Chỉ dùng train Jan–Apr và validation May; không chấm June, không bổ sung tháng 7, không đổi bản sản xuất.
- Dùng lại CV/tháng 5 nhiều lần có thể tạo lạc quan khi chọn bản. Kết quả chỉ so các nhóm đã thử ở siêu tham số hiện tại, không chứng minh tối ưu toàn cục.

## Tệp cần dùng

- summary.csv, joint_comparison.csv: bảng tóm tắt và so sánh chung.
- results.csv, predictions/: đủ 64 bảng dự đoán CV/validation và điểm số của 8 bản × 2 dịch vụ.
- models/: 16 mô hình fit Jan–Apr để tái sử dụng; không thay mô hình F1 chính.
- protocol.json, data_audit.json, manifest.json: nguồn, cấu hình, giả định, hash và kiểm chứng.
- figures/weather_calendar_ablation.svg và .png: biểu đồ đưa lên web.

![So sánh lịch và thời tiết](figures/weather_calendar_ablation.svg)
