# Bước 6 — Baseline và đánh giá chung

Đã chạy bốn baseline riêng trên Yellow và Green, dùng đúng các tập bước 5. Không huấn luyện thuật toán học máy và không chấm test thật tháng 6.

## Kết quả validation tháng 5

| Dataset | Baseline | MAE | RMSE |
|---|---|---:|---:|
| Yellow | Dự báo 0 | 184,231720 | 229,385638 |
| Yellow | lag_1 | 41,357258 | 59,298910 |
| Yellow | lag_24 | 43,412903 | 67,052860 |
| Yellow | **lag_168** | **30,768817** | **48,503046** |
| Green | Dự báo 0 | 6,134140 | 10,517331 |
| Green | lag_1 | 2,663038 | 4,342881 |
| Green | lag_24 | 2,864919 | 5,110276 |
| Green | **lag_168** | **2,436828** | **3,999227** |

Baseline đối chiếu là lag_168 cho mỗi bộ, lựa chọn chỉ bằng tháng 5. Không suy ra Green dự báo tốt hơn Yellow chỉ từ MAE tuyệt đối vì khác quy mô số lượt.

## Những gì đã tạo

- evaluation.py: MAE/RMSE, bảng dự đoán có khóa, clipping âm về 0, sai số có dấu và scorer dùng trong GridSearchCV.
- baselines.py: dự báo không cần fit, chọn baseline theo validation, chế độ test có điều kiện.
- 40 Parquet: 4 baseline × (train + validation + 3 validation fold CV) × 2 dịch vụ. Mỗi file độc lập theo tập/dịch vụ/baseline; có run_id.
- baseline_metrics.csv, baseline_cv_summary.csv, baseline_errors_by_zone_hour.csv, selected_baseline.json, baseline_manifest.json.

Các fold CV có trọng số bằng nhau khi tính mean; std dùng ddof=0, mô tả ba fold hiện có. Đây không phải khoảng tin cậy hoặc độ lệch chuẩn giữa nhiều lần thử độc lập.

## Kiểm chứng

Sau rà soát có 13 ca kiểm thử đạt: tính tay MAE/RMSE và chặn âm, vector lỗi/lệch thứ tự/kiểu, số rất lớn, khóa/tham chiếu cả nhãn, baseline không dùng nhãn, chỉ chọn bằng validation, bảo vệ test trong chế độ mặc định, scorer sklearn dùng cùng clipping/đổi dấu, manifest trùng/sai định danh, lựa chọn/nguồn thay đổi phải dừng trước khi mở test và thứ tự test không phụ thuộc thứ tự manifest.

Trên dữ liệu thật đã kiểm tra toàn bộ 40 file: khóa/nhãn khớp split nguồn, dự báo khớp cột lag hoặc 0, MAE/RMSE khớp sklearn, CV mean/std khớp phép tính độc lập, lựa chọn baseline khớp bảng tháng 5. Không đọc Parquet test để chấm trong lần phát triển này.

Toàn bộ bảng lỗi theo vùng/giờ được đối chiếu bằng công thức/sklearn độc lập. Khi tái chạy sau rà soát, các giá trị trong 40 dự đoán, bảng điểm/CV/phân tích lỗi và hash nguồn giữ nguyên; chỉ run_id thay đổi để nhận biết lần chạy.

Sau khi tích hợp bước 6, đã chạy toàn bộ 38 ca kiểm thử bước 1–6 và đều đạt; log tại bước 7/Ket_qua/kiem_thu_sau_buoc_6.log. Việc chấm test trong ca kiểm thử chỉ dùng dữ liệu GIẢ trong thư mục tạm, không phải test thật của dự án.

Lần rà soát tiếp theo bổ sung kiểm tra và chạy đủ 43 ca bước 1–6, đều đạt; log mới: kiem_thu_toan_bo_sau_ra_soat_buoc_6.log. Kết quả baseline không thay đổi; chi tiết ở Bao_cao_ra_soat_buoc_6.md của bước 7.

## Giới hạn và bước tiếp

lag_24/168 là giờ thực đã trôi qua, có thể khác cùng giờ địa phương qua DST. Baseline dùng lịch sử quan sát cuốn chiếu một bước. Các số 0 vẫn kế thừa giả định nguồn đầy đủ từ bước 2. Chưa biết bốn mô hình sẽ cải thiện được bao nhiêu; cần chạy thực nghiệm.

Tiếp theo bước 7 hoàn thiện gói bàn giao/hướng dẫn để bốn thành viên huấn luyện, CV và lưu pipeline/kết quả thống nhất. Khi nhóm đã chốt phương án mới dùng --include-test; code giữ baseline đã chọn bằng validation và không chọn lại theo test.
