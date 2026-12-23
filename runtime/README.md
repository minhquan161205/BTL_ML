# Runtime suy luận

Linear V2 có hai bản xuất riêng trong linear_1_8, chạy cùng sklearn1.8.0 của web/Ridge/Tree/RF. Checkpoint gốc1.7 trong thư mục thành viên giữ nguyên byte, không huấn luyện lại. Không nạp checkpoint gốc bằng1.8 để suy luận.

`scripts/prepare_linear_runtime.py` dựng SplineTransformer/BSpline native từ knots, hệ số và kích thước đã học; giữ preprocessing, hệ số OLS/IRLS, biến đổi mục tiêu. Manifest ghi cảnh báo nhập bản cũ và nguồn/hash. Hai bản xuất mới được nạp lại dưới chế độ cảnh báo phiên bản là lỗi, đối chiếu đủ29.280 dự báo May/June: sai khác lớn nhất1.14e-13. Đây là đối chiếu chức năng để chuyển runtime, không phải đánh giá khả năng tổng quát hóa mới.

Ví dụ tại gốc repo:

```powershell
run_model.cmd core runtime/linear.py --service yellow --input Chuan_bi_chung/05_Chia_tap_va_tien_xu_ly/Ket_qua_v2/Yellow/03_Test/yellow_test.parquet --output outputs/linear_predictions.csv
```

API Python: `from runtime.linear import load_linear`. Đầu vào F2 đúng21 cột. Thời tiết giờ đích vẫn là giả định của mô hình gốc; export không biến thời tiết đã lưu thành dự báo thời tiết biết trước. Khi nguyên bản Linear hoặc tham số học thay đổi, tạo lại export/manifest bằng script; không đổi riêng file pickle.

Profile Python3.13/sklearn1.7 còn tùy chọn để dùng đúng checkpoint gốc; không còn là yêu cầu cho việc suy luận bằng bản xuất1.8.

## Worker bản đồ

map_worker.py là tiến trình JSON-lines được web/map_api.py gọi khi bấm Chạy dự báo; dùng Python nền của web venv hoặc TAXI_INFERENCE_PYTHON. Chia sẻ Chronos CPU giữa Yellow/Green, xác minh SHA RF trước nạp, chỉ truyền lịch sử trước origin và không fit. Kết quả60 dòng/10 vùng×6 giờ; h1 RF–Chronos50/50, còn lại Chronos direct6. Đầu ra inference không có nhãn giờ đích. Lỗi runtime ghi outputs/map_runtime/worker.log; cache dự báo ở outputs/map_cache. Xem web/README.md.


## Trạng thái Linear hiện tại

Bản chính là Linear V2, run20261223T053030Z_bb00e2ab; có đủ dự báo validation May và test June của cả Yellow/Green. Các hướng dẫn V1 trong README thư mục thành viên là tài liệu lịch sử trước lần bàn giao này, không thể dùng trạng thái "chưa chấm test" ở đó để kết luận về V2 hiện tại. Bản checkpoint gốc1.7 còn nguyên; bản native1.8 chạy chung môi trường web được kiểm tra lại bằng scripts/verify_native_linear.py.

## Bản cơ bản F1

Bốn checkpoint Linear/RF tái lập tương đương nằm ở [basic_f1/README.md](basic_f1/README.md). Ridge F1 và Tree original vẫn ở thư mục mô hình tương ứng. Bảng so sánh cơ bản dùng May có chủ đích, không trộn kết quả này vào bảng bản tối ưu June.
