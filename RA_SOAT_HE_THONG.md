# Rà soát và dọn hệ thống — 18/12/2026

**Cập nhật sau rà soát.** Đã khôi phục hai pipeline RF V2 cùng hồ sơ CV gốc và [chấm tháng 6](Mo_hinh/04_Random_Forest/rf_v2/Ket_qua/Test_thang_6/README.md). MAE tháng 6 của Yellow là 19,7533 và Green là 1,7385. Đã cập nhật kiểm tra bàn giao để chạy RF V2 và giao diện Ridge hiện tại. Phần dưới ghi nhận trạng thái ở thời điểm rà soát trước đó.

Phạm vi thống nhất: **chỉ tháng 1–6/2023**, riêng Yellow và Green. Train tháng 1–4, CV mở rộng bên trong train, validation tháng 5, test tháng 6.

## Đã sửa và dọn

- Gỡ toàn bộ nhánh xử lý dữ liệu ngoài sáu tháng tôi đã thêm vào Decision Tree: mã chuẩn bị, raw cache, bảng dự đoán, dữ liệu xử lý và khoảng bootstrap. Tạo lại bảng điểm, báo cáo và biểu đồ chỉ trong phạm vi được giao.
- Giữ nguyên hai R2 đã chọn và hai cây gốc đối chứng, không huấn luyện lại mô hình cuối và không đổi điểm tháng 5–6.
- Dọn 60 lượt smoke có cờ smoke_only=true của Linear/Ridge/Random Forest; giữ nguyên mã mô hình và dữ liệu kết quả chính còn có trên máy.
- Dọn đầu ra kiểm tra R2 trùng, bản thử đã dọn trước đây và thư mục rà soát tạm; dọn bytecode cache có thể tạo lại.
- Sửa script kiểm tra grid chung để dùng factory/config hiện tại của Ridge, chọn entry point cụ thể và tính số cấu hình thực tế.
- README chính chuyển ensemble thành phần tùy chọn, hướng dẫn vào bốn thuật toán chính trước; cập nhật nơi lưu kết quả Decision Tree.

## Kiểm chứng

| Kiểm tra | Kết quả |
|---|---|
| Unit test phần chung 1–6 | 43/43 đạt |
| Unit test dự báo Random Forest | 4/4 đạt |
| Unit test R2 | 3/3 đạt |
| Grid trên dữ liệu giả | 64 cấu hình, 192 CV fits, 7 refits đạt |
| Dữ liệu hai phiên bản đặc trưng, hai dịch vụ | Đúng năm/tháng train-validation-test; tính lại đặc trưng và đối chiếu fold đạt |
| Gói Decision Tree cuối | Hash mô hình, nhãn/khóa, dự đoán, MAE/RMSE, tổng hợp vùng/giờ và phạm vi đạt |

Kiểm tra grid là kiểm tra tương thích tham số, không đo chất lượng thật; Ridge chỉ chạy coarse grid, không tái tạo tìm alpha fine thích nghi. Không chạy lại tìm tham số hay huấn luyện đầy đủ các mô hình chỉ để dọn thư mục.

## Điểm còn thiếu có sẵn trong workspace

**Chưa thể xác nhận toàn hệ thống có đầy đủ kết quả cuối.** Trước khi xóa, các lượt đã dọn đều là smoke, không phải mô hình chính.

- Linear Regression: không tìm thấy checkpoint joblib chính trong thư mục mô hình hiện tại.
- Random Forest: không tìm thấy checkpoint joblib chính trong thư mục mô hình hiện tại.
- Ridge: chỉ còn 4 checkpoint F1/F2 trong Ket_qua_tai_lap/mo_hinh; thiếu thư mục Ket_qua như README mô tả, kèm các bảng điểm và hình. Có 7 liên kết tài liệu trỏ tới đầu ra thiếu. Giữ các mô hình tái lập này; không xóa tài liệu/bảng mô tả chỉ vì đầu ra chưa có trên máy.
- Kiểm tra nạp dự đoán validation của các pipeline dạng run cũ không tìm được bộ artifact chính hoàn chỉnh để đối chiếu. Decision Tree được kiểm tra riêng bằng verify_final.py và đạt; không suy ra các mô hình khác cũng đã đạt.
- Tháng 6 của Decision Tree đã từng được xem trong quá trình thử nghiệm. Vẫn báo cáo đúng vai trò test theo cách chia chung, nhưng không tuyên bố đây là kiểm chứng hoàn toàn độc lập chưa từng xem.

Các đầu ra thiếu cần lấy lại từ thành viên/Git hoặc chạy lại quy trình tương ứng. Việc dọn này không tạo thay kết quả thật hoặc thay đổi mô hình của thành viên khác.

## Kết quả R2 giữ nguyên

| Dataset | Validation MAE tháng 5 | Test MAE tháng 6 | Test RMSE tháng 6 |
|---|---:|---:|---:|
| Yellow | 22.616167 | 22.985156 | 34.457104 |
| Green | 1.939493 | 1.894822 | 2.994844 |

Báo cáo chi tiết: [BAO_CAO_TONG_HOP.md](Mo_hinh/03_Decision_Tree/Ket_qua_chinh/BAO_CAO_TONG_HOP.md).

## Giữ và khôi phục

Giữ raw tháng 1–6, đầu ra pipeline chung, mã bốn thuật toán và mở rộng đang dùng, mô hình gốc/R2, bằng chứng CV/thử nghiệm, tài liệu môn học và các bản bàn giao. Ensemble còn nguyên dưới dạng mở rộng tùy chọn; chưa có đủ căn cứ để xóa một phần công việc riêng của nhóm.

Bản lưu trước dọn: outputs/system_cleanup_20261218/before_scope_cleanup.zip. Đã kiểm tra CRC và SHA256 từng file trước khi xóa. Biên nhận có danh sách file/đường dẫn ở outputs/system_cleanup_20261218/cleanup_receipt.json và bản sao trong gói Decision Tree. Bản sao lưu cũ của thí nghiệm Decision Tree vẫn giữ nguyên.

Các tên file/đường dẫn cũ trong biên nhận sao lưu là dấu vết khôi phục, không phải mã hoặc đầu ra đang chạy. Mốc 2023-07-01 trong code chia tập là cận trên không bao gồm của test tháng 6 và cần được giữ.

Chưa commit hoặc push.

## Cập nhật Decision Tree theo yêu cầu giữ F1 gốc

Bản chính hiện tại chỉ dùng 9 đặc trưng F1 (18 cột sau one-hot vùng), bỏ 16 biến tự tạo. Hai checkpoint R2 đã fit lại trên Jan–Apr với đúng tham số cũ; lựa chọn dựa vào CV/tháng 5, trước chấm lại test. Cây gốc đối chứng giữ nguyên. Báo cáo chi tiết và metrics.csv của Decision Tree đã được tạo lại. Các nhận định toàn hệ thống trong cuộc rà soát trước là ảnh chụp tại thời điểm đó.
