# Rà soát toàn hệ thống

**Kết luận:**18 nhóm kiểm tra tự động đều PASS; các luồng web chính đã được kiểm tra trực tiếp trên browser. Không ghi nhận lỗi chức năng còn lại trong phạm vi đã kiểm. Đây không phải cam kết không thể phát sinh lỗi ở mọi thiết bị hay đầu vào.

## Các phần đã kiểm tra

| Phần | Kết quả |
|---|---|
| Dữ liệu | Đọc12 file raw Yellow/Green, tự tổng hợp lại theo giờ và đối chiếu; chọn10 vùng theo tháng1; chỉ dùng Jan–June2023 |
| Đặc trưng/chia tập | F1/F2, nhãn, lag/rolling, train27.110, validation7.440, test7.200 mỗi dịch vụ và3 fold thời gian đều khớp |
| Linear chính | Bản native sklearn1.8 dự báo lại29.280 điểm May/June khớp; nguyên bản1.7 giữ nguyên byte |
| Ridge |4 checkpoint F1/F2 và6 bảng dự báo khớp; factory tương tác độc lập với Linear |
| Decision Tree | R2 và original, dự báo, checksum, thống kê tháng/vùng/giờ đều khớp; giữ F1 chín cột nguồn |
| RF | Hai pipeline V2, dự báo May/June và luồng CSV mẫu chạy đúng |
| Bản cơ bản | Ridge F1/Tree original còn nguyên;4 bản Linear/RF tương đương đã tái lập từ recipe cố định, chỉ fit Jan–Apr, khớp29.760 dự báo May trong sai số làm tròn6e-7 |
| Điểm cộng | RF–Chronos50/50 giữ nguyên; kiểm tra công thức, dữ liệu lịch sử, DST và dự báo thật |
| Đa bước/khoảng |44 bảng dự báo;4 lần dự báo60 điểm từ đầu;2 chính sách tích hợp;26 checksum đầu vào; từ chối actual hiện tại/tương lai |
| Thử nghiệm cũ |188 bảng dự báo kiểm lại khóa/nhãn, phạm vi và sai số; không yêu cầu dựng lại112 weights phụ đã chủ động tinh gọn |
| Code |252 tệp Python và16 cell Python trong notebook kiểm tra cú pháp;39 unit test Python và288 kiểm tra component Node đạt |
| Web/browser | Cả4 tab; desktop/mobile; CSV download, CSV mẫu RF, map archived/inference, zoom/pan/chọn vùng và biên June30 |
| Môi trường/Git | pip check đạt; kết quả và4 checkpoint cơ bản tái lập không bị ignore; không tệp vượt100MiB |

## Lỗi và thiếu sót đã xử lý

1. Khôi phục phần tổng hợp series/ranks của Tổng quan; kiểm tra đủ5 lựa chọn mô hình, dịch vụ/tháng/ngày/vùng, MAE và baseline.
2. Đổi map theo ảnh mẫu, rồi kiểm tra browser thật; sửa thanh nav tràn dọc trên mobile, chữ trong ô thực tế và nhãn so sánh cơ bản không còn ghi thêm mô hình điểm cộng.
3. Bổ sung4 checkpoint F1 tái lập tương đương của Linear/RF tại runtime/basic_f1. Không dùng nhầm smoke_only và không gọi bản tái lập là tệp gốc.
4. Kiểm tra suy luận map bắt buộc refresh ở lượt đầu, sau đó mới kiểm cache; tránh ghi nhận cache hit thành lần chạy mô hình mới.
5. Đồng bộ metadata map, mô tả F2 là thời tiết lịch sử tổng hợp theo xác nhận của nhóm, kiểm cú pháp notebook và bỏ cảnh báo dtype do chính test dữ liệu xấu tạo ra.
6. Chặn3 script tinh gọn/đồng bộ tài liệu cũ chạy lại sau khi có map, để tránh ghi đè tài liệu mới hoặc cập nhật sai fingerprint của Linear runtime.

## Kết quả bản tối ưu tháng6

| Mô hình | Yellow MAE | Yellow RMSE | Green MAE | Green RMSE |
|---|---:|---:|---:|---:|
| Linear | 21.0840 | 32.0162 | 1.8003 | 2.7821 |
| Ridge | 21.3063 | 31.4942 | 1.8240 | 2.7781 |
| Decision Tree | 22.9852 | 34.4571 | 1.8948 | 2.9948 |
| Random Forest | 19.7533 | 29.8903 | 1.7385 | 2.7009 |
| RF–Chronos50/50 | 19.2285 | 29.1107 | 1.7035 | 2.6403 |

Bảng cơ bản dùng May/F1 có chủ đích. Bảng trên là bản tối ưu, đầu vào/cách mở rộng khác nhau; không coi là phép so sánh chỉ thay mỗi thuật toán. Không sửa điểm số trong lượt rà soát.

## Giới hạn còn lại

- Đánh giá hiện tại là hồi cứu trên2023; June đã được xem trong phát triển, chưa có holdout mới độc lập. Nguồn pretraining Chronos có NYC TLC, chưa loại trừ trùng dữ liệu.
- Ranh giới map đã khớp20/20 vùng, hiển thị được trên OSM, nhưng chưa đối chiếu trực tiếp ZIP chính thức/topology toàn diện. Đây là demo dữ liệu lịch sử, chưa phải nguồn taxi thời gian thực.
- F2 giữ thời tiết/lượng mưa lịch sử tổng hợp của giờ đích như nhóm đã xác nhận; bản map RF–Chronos/Chronos không cần F2. Snapshot tái tạo đúng đầu vào; hai CSV gốc chưa phục hồi.
- Máy mới cần setup web/core; suy luận Chronos cần thêm dependencies/weights theo manifest07. Profile1.7 chỉ cần nếu chạy lại đúng bản Linear gốc, không cần cho bản xuất1.8/web.
- Kiểm tra browser bao phủ các luồng ghi trong biên nhận, không đại diện mọi trình duyệt/thiết bị/đầu vào.

## Chạy và kiểm tra

- Mở web: start.cmd.
- Kiểm tra toàn bộ: `.venv-web/Scripts/python.exe -B -X utf8 scripts/run_full_audit.py`. Không fit lại mô hình.
- Kiểm tra bản cơ bản tái lập: scripts/recover_basic_checkpoints.py mặc định chỉ replay, không fit. Chỉ --rebuild mới fit tệp bị thiếu theo recipe cố định.
- Biên nhận/log: scripts/Ket_qua_kiem_tra_toan_bo_20261223/summary.json và các log cùng thư mục.
- Browser: web/map_resources/browser_verification.json, có hash mã nguồn được kiểm. Một số receipt cũ còn ghi browser chưa kiểm; biên nhận browser mới này thay thế phần trạng thái đó.
- Bản cơ bản: runtime/basic_f1/README.md; Linear hiện tại: runtime/README.md. README V1 của thành viên là hồ sơ lịch sử, không thay thế trạng thái V2 hiện tại.

Giữ nguyên592 tệp gốc được bảo vệ, checkpoint và bảng điểm chính; bổ sung bản tái lập vào runtime riêng. Chưa stage, commit hay push.

## Dọn sau rà soát

Đã xóa51 tệp tạm/cache/bản sao, giải phóng1,565 MiB; giữ file Word tham khảo và toàn bộ dữ liệu, kết quả, checkpoint, dependencies. Đã kiểm tra lại18 test backend,288 kiểm tra Node,13 tài nguyên HTTP và4 phạm vi RF;592 tệp gốc và các runtime checkpoint giữ nguyên SHA. Biên nhận: scripts/Ket_qua_tinh_gon_20261223/cleanup_after_audit_20261224.json. Cache dự báo/Python có thể tự sinh lại khi chạy.
