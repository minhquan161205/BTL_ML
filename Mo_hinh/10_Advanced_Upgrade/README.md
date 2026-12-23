# Nâng cấp dự báo taxi: thực nghiệm trước, tích hợp sau

Phạm vi giữ nguyên: Yellow/Green, 10 vùng mỗi dịch vụ, tháng1–6/2023. Bốn thư mục mô hình gốc và bản RF–Chronos50/50 không bị thay checkpoint hoặc số liệu. Tab map demo hiện đã triển khai riêng trong web; xem web/README.md.

## Các hướng được thực nghiệm

| Hướng | Cấu hình |
|---|---|
| Ensemble học từ dự báo ngoài mẫu | Ridge hai cấu hình; CatBoost residual hai cấu hình; gating; thêm tín hiệu liên vùng; kết hợp thêm official TabM |
| Đặc trưng liên vùng | Năm vùng tương quan chọn bằng train, lịch sử giờ trước và tổng toàn thành phố; ablation CatBoost own/spatial |
| Mạng đồ thị–thời gian | TCN không đồ thị / đồ thị tương quan cố định / đồ thị thích nghi; mỗi loại seeds42/73 |
| Đa bước | Dự báo trực tiếp6 giờ, báo cáo giờ1/3/6; RF MIMO, CatBoost MIMO, TCN, Chronos, RF–Chronos trực tiếp |
| Độ bất định | Khoảng80%/90%, hai cửa sổ168/336 giờ; chọn chung bằng interval score tháng5 |

Đây là các cấu hình đại diện đã chốt trước lượt chạy; không có tuyên bố đã tìm hết mọi kiến trúc hoặc đạt tối ưu toàn cục. TCN là triển khai nhỏ theo ý tưởng mạng thời gian/đồ thị, không phải bản Graph WaveNet chính thức. RF đa bước là mô hình MIMO mới, không đồng nhất với RF V2 một giờ của thành viên.

## Chia dữ liệu và lựa chọn

Jan–Apr fit. OOF mở rộng Feb/Mar/Apr cho meta; TabM được fit lại từng prefix. Kiểm tra prefixJan–Mar→Apr cho đa bước, prefixFeb–Mar→Apr cho meta. May chọn **một cấu hình chung cho cả Yellow/Green** theo trung bình MAE/MAE-lag168; đa bước thêm các đích1/3/6 và trung bình hai seed đã khai báo. Khóa trước so June. Không refit thêm May. Toàn bộ6 nhãn của mỗi mẫu đa bước phải nằm trong cùng phân vùng; May7.390 và June7.150 mẫu/đích, bảng một giờ vẫn7.440/7.200.

June đã được xem trong nghiên cứu trước: kết luận hồi cứu, chưa phải holdout mới độc lập. Chưa loại trừ NYC TLC trùng nguồn pretraining Chronos. Khoảng dự báo chỉ công bố độ phủ thực nghiệm trên chuỗi phụ thuộc thời gian.

## Chạy lại

Lượt chạy hiện tại dùng Python3.14, sklearn1.8.0, torchCPU2.14.0; các gói mô hình tại `outputs/modern_model_deps`. Cần các dữ liệu gom giờ bước2, vùng bước3, chia tập bước5; kết quả/checkpoint05–09 làm đối chứng/OOF; weights `outputs/pretrained/chronos-3-mini` đúng manifest07. Các thư mục dependencies/weights trong outputs chưa tự động theo Git; chuẩn bị theo manifest và requirements của các thư mục05–09 nếu clone sang máy khác.

Tại gốc repo, sửa `OUT` trong `common.py` sang một thư mục kết quả mới, rồi chạy theo thứ tự (không ghi đè lượt đã bàn giao):

```powershell
python -B -X utf8 Mo_hinh/10_Advanced_Upgrade/common.py
python -B -X utf8 Mo_hinh/10_Advanced_Upgrade/capture_environment.py
python -B -X utf8 Mo_hinh/10_Advanced_Upgrade/run_stacking.py
python -B -X utf8 Mo_hinh/10_Advanced_Upgrade/run_multihorizon.py
python -B -X utf8 Mo_hinh/10_Advanced_Upgrade/run_chronos_multihorizon.py
python -B -X utf8 Mo_hinh/10_Advanced_Upgrade/run_intervals.py
python -B -X utf8 Mo_hinh/10_Advanced_Upgrade/test_causality.py
python -B -X utf8 Mo_hinh/10_Advanced_Upgrade/finalize.py
python -B -X utf8 Mo_hinh/10_Advanced_Upgrade/verify_final.py
python -B -X utf8 Mo_hinh/10_Advanced_Upgrade/integrate_web.py
```

`common.py` mặc định trỏ `Ket_qua_20261223`; sửa OUT cho lượt chạy mới. `run_stacking.py` dùng lại OOF TabM đã có; `run_chronos_multihorizon.py` có cache chunk. Những script khác fit lại checkpoint trong namespace10 nếu chạy lại. Tuyệt đối không dùng June để thay lựa chọn May sau đó.

## Đầu ra

`Ket_qua_20261223/final/KET_QUA_TONG_HOP.md`: kết luận và bảng toàn hệ thống. `final/*.csv`: điểm đầy đủ; `final/figures/*.png`: biểu đồ; `final/adoption.json`: quyết định; `final/verification.json`: kiểm tra dữ liệu và replay inference. Các thư mục stacking, multihorizon, intervals lưu cấu hình, checkpoint, dự báo parquet và CV. `protocol.json` lưu SHA256 các file gốc được bảo vệ.

Web chỉ thêm một mục thu gọn “Dự báo nhiều giờ và khoảng dự báo” trong tab So sánh. Mở bằng start.cmd như trước. Điều phối cũ vẫn ghi rõ RF V2; tab Bản đồ đã nối mô hình50/50 và đa bước, vẫn không có dữ liệu trực tiếp.

`forecaster.MultiHorizonForecaster` là adapter inference thật cho mô hình đa bước đã chọn; đầu vào gồm toàn bộ10 vùng từ Jan1 tới giờ trước dự báo, không nhận nhãn hiện tại/tương lai. Hỗ trợ origin May/June2023 mà cả6 giờ đích còn trong June30. CLI:

```powershell
python -B -X utf8 Mo_hinh/10_Advanced_Upgrade/forecaster.py --service yellow --history history.csv --origin 2023-06-02T00:00:00-04:00 --output predictions.csv
```

CSV lịch sử gồm `target_hour,zone_id,pickup_count`, đầy đủ giờ và đúng10 vùng. Adapter một giờ50/50 đã có tại `09_RF_Chronos_Validation/ensemble.py`. Tab Bản đồ dùng các adapter này qua /map/forecast và /map/jobs; có chế độ riêng /map/saved để đọc dự báo lưu.

`forecaster.TaxiForecastSystem` trả60 dòng cho10 vùng ×6 giờ: giờ1 dùng champion50/50, giờ2–6 dùng mô hình đa bước đã chọn. Có khoảng90% ở giờ1 khi lịch sử khớp bộ hiệu chỉnh đã kiểm chứng; với lịch sử tùy chỉnh phải thu thập/replay thêm sổ dự báo–thực tế để hiệu chỉnh, vì vậy adapter trả khoảng thiếu thay vì dùng sai khoảng cũ. Không gán khoảng một giờ cho các đích xa hơn.

CLI mặc định dùng chính sách `system` này; `--mode direct` dùng duy nhất mô hình đa bước để đối chiếu thực nghiệm. Cột `interval_status` ghi rõ khi chưa có hiệu chỉnh phù hợp.

Các họ mạng độc lập có thể chạy ở những tiến trình riêng bằng `run_multihorizon.py --only TCN_fixed_graph` và `--only TCN_adaptive_graph`; sau khi đủ mọi cấu hình, `--collect` gộp bảng May, khóa lựa chọn rồi mới chấm June. Tiến trình dùng checkpoint và bảng đã hoàn thành để tiếp tục. Khi có chạy đồng thời, thời gian fit chỉ mô tả chi phí của lượt chạy, không phải benchmark tốc độ giữa thuật toán trong điều kiện kiểm soát.
