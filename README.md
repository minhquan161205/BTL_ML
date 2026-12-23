# Dự báo lượt đón taxi theo khu vực và thời gian

NYC TLC Yellow/Green Taxi, tháng 1–6/2023, 10 vùng cố định mỗi dịch vụ. Bốn mô hình môn học: Linear, Ridge, Decision Tree, Random Forest. Phần nâng cấp giữ RF–Chronos 50/50 cho một giờ, Chronos trực tiếp cho các giờ xa hơn và khoảng dự báo một giờ đã hiệu chỉnh.

Trạng thái và giới hạn hiện tại: [RA_SOAT_HE_THONG.md](RA_SOAT_HE_THONG.md). Đã có kết quả đầy đủ để xem và so sánh. Linear đã có bản xuất suy luận1.8; F2 đã có snapshot đầu vào để tái tạo. CSV nguồn gốc/thời điểm phát hành thời tiết vẫn cần phân biệt với snapshot. Không có dữ liệu taxi trực tiếp; đã có tab Bản đồ demo lịch sử.

## Xem kết quả

Nhấp **start.cmd** ở gốc repo. Trong tab **So sánh**, mở **Dự báo nhiều giờ và khoảng dự báo**. Tab Bản đồ chạy RF–Chronos/Chronos từ lịch sử hoặc xem kết quả đã lưu, đích 1/3/6 giờ; các trang kết quả vẫn đọc bảng đã chốt. Luồng CSV của Điều phối vẫn dùng RF V2.

Máy mới: cài Python 3.14, chạy `py -3.14 scripts/setup_environments.py --profile web`, rồi start.cmd. `setup.cmd` mặc định chuẩn bị web/core1.8, dùng được cả bản xuất Linear. Profile1.7/Python3.13 chỉ tùy chọn qua `setup.cmd --profile linear` khi cần nạp checkpoint gốc. Không hạ sklearn toàn máy.

Mở server thủ công: `.venv-web/Scripts/python.exe -B -X utf8 web/server.py`, truy cập http://127.0.0.1:8765. Không mở HTML qua file://. Xem [web/README.md](web/README.md), [ENVIRONMENTS.md](scripts/ENVIRONMENTS.md).

## Tài liệu và đầu ra

| Phần | Tài liệu |
|---|---|
| Chuẩn bị dữ liệu, chia tập, baseline | [README](Chuan_bi_chung/README.md) |
| Linear | [Trạng thái và runtime Linear](runtime/README.md) |
| Ridge | [README](Mo_hinh/02_Ridge_Regression/README.md) |
| Decision Tree | [README](Mo_hinh/03_Decision_Tree/README.md) |
| Random Forest | [README](Mo_hinh/04_Random_Forest/README.md) |
| RF–Chronos50/50 và kiểm chứng | Mo_hinh/07_Strong_Models/Ket_qua_blend_20261222 và Mo_hinh/09_RF_Chronos_Validation |
| Đa bước, khoảng dự báo, adapter ứng dụng | [README](Mo_hinh/10_Advanced_Upgrade/README.md) |
| Bảng và biểu đồ tổng hợp | [KET_QUA_TONG_HOP.md](Mo_hinh/10_Advanced_Upgrade/Ket_qua_20261223/final/KET_QUA_TONG_HOP.md) |

05–08 lưu các thực nghiệm trước. `Mo_hinh/ensemble/train.ipynb` là thử nghiệm phụ, đã sửa factory theo API Linear hiện tại nhưng chưa chạy lại toàn bộ; không phải bản RF–Chronos50/50 đang dùng.

## Quy tắc đánh giá

Mỗi dịch vụ: train tháng1–4 có27.110 mẫu, validation tháng5 có7.440, test tháng6 có7.200; ba fold mở rộng trong train; chọn vùng bằng tháng1. Dự báo đa bước dùng7.390 mẫu May và7.150 June mỗi đích để cả sáu giờ nhãn cùng tập. Không so trực tiếp các bảng khác số mẫu.

F1 có9 đầu vào. Theo xác nhận của nhóm, Linear/Ridge tối ưu dùng F2 có21 đầu vào, gồm **thời tiết và lượng mưa lịch sử đã tổng hợp của giờ đích**, không phải dự báo thời tiết. Giữ nguyên dữ liệu và kết quả F2 để đánh giá hồi cứu có sử dụng thời tiết thực tế. Bản cơ bản F1 so cùng lịch sử taxi; bảng tối ưu có các đầu vào khác nhau, không dùng để khẳng định mọi đầu vào đã biết trước giờ dự báo thực tế.

MAE/RMSE dùng dự báo không làm tròn, chặn âm về0. Web lưu chuỗi sáu chữ số, bảng điểm giữ số nguồn đầy đủ. June đã được xem nhiều lần: đánh giá hồi cứu, không phải holdout mới. Chưa loại trừ trùng NYC TLC với nguồn pretraining Chronos.

## Chạy lại

RF/Ridge/Tree và bản xuất Linear trong runtime/linear_1_8 đều dùng sklearn1.8.0. Bản xuất Linear đã khớp29.280 dự báo, sai khác tối đa1.14e-13, không fit lại và không thay checkpoint gốc. Bản gốc1.7 còn nguyên và chỉ cần profile cũ nếu muốn dùng nguyên bản. Xem [runtime/README.md](runtime/README.md). Dùng `run_model.cmd core script.py` hoặc `run_model.cmd linear script.py`; train theo README từng thành viên.

Raw gồm12 file tháng1–6 trong data_yellow/data_green, không theo Git. Tái tạo tuần tự bước1–6 theo README phần chung. F2 đã tái tạo được bằng snapshot Nguon_F2/weather_snapshot.parquet, trích đúng số liệu từ features_all_v2 đã có. Hai CSV gốc vẫn chưa phục hồi; snapshot không được gắn nhãn là nguồn gốc hoặc forecast biết trước. Xem [Nguon_F2/README.md](Chuan_bi_chung/04_Tao_dac_trung/Nguon_F2/README.md).

Chronos/các thử nghiệm nâng cấp có requirements riêng. Weights và dependencies trong outputs không theo Git; chuẩn bị theo manifest07 và README09/10 khi chuyển máy.

## Kiểm tra và Git

Chạy `python -B -X utf8 scripts/audit_system_core.py`, `scripts/audit_archived_experiments.py`, `scripts/check_push_results.py`; kiểm tra web bằng `node web/test_comparison.cjs` và `node web/test_upgrades.cjs`.

Kết quả chính trong Mo_hinh, Chuan_bi_chung, scripts và web được Git cho phép. Raw, venv, cache, ZIP và outputs bị loại có chủ đích. Kiểm tra trước khi tự commit/push. Chưa commit hoặc push.

## Tinh gọn và chuẩn bị map

Đã dọn 1058.34 MiB file dư; giữ các mô hình chính, bảng so sánh và checkpoints thí nghiệm được chọn. Weights08 không được chọn đã xóa có biên nhận; full replay mọi ứng viên cần tái tạo theo công thức cũ.

Đã có tab Bản đồ, GeoJSON nền offline263 feature và dự báo cho20/20 vùng của hai dịch vụ. Xem [Kế hoạch map](web/map_resources/KE_HOACH_MAP.md). Đã kiểm tra chức năng map qua HTTP và suy luận CPU thực; kiểm chứng ngoài mẫu và giao diện trên trình duyệt thật còn để sau.


Bản đồ đã chỉnh theo ảnh mẫu: nền đường phố, vùng vàng–cam, popup và cột chi tiết/đồ thị/xếp hạng; mặc định xem dự báo đã lưu. Có Internet để xem đường phố, mất mạng vẫn còn ranh giới vùng. Lỗi Tổng quan trống đồ thị/xếp hạng đã sửa; `node web/test_dashboard.cjs` kiểm tra thêm bộ lọc ngày/vùng,5 mô hình, CSV và Điều phối.


## Kiểm tra toàn hệ thống

Chạy `.venv-web/Scripts/python.exe -B -X utf8 scripts/run_full_audit.py`. Bộ kiểm tra không huấn luyện lại mô hình; lưu log và kết quả tại scripts/Ket_qua_kiem_tra_toan_bo_20261223. Giao diện đã được kiểm tra thực trên browser desktop/mobile; bằng chứng theo mã nguồn tại web/map_resources/browser_verification.json. Tài liệu trạng thái hiện tại: RA_SOAT_HE_THONG.md.

Bản cơ bản Linear/RF hiện có checkpoint tái lập tương đương ở runtime/basic_f1, khớp dự báo May đã công bố; không phải byte gốc. Các script refresh_project_status.py/close_compaction.py/finish_compaction.py thuộc đợt tinh gọn cũ, được chặn chạy lại sau khi đã có map để tránh ghi đè trạng thái/provenance mới.
