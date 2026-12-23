# Nghiệm thu cuối nền tảng dự án taxi

Ngày 02/12/2026. Kết luận: các kiểm tra đã thực hiện đều đạt; có thể bàn giao để thành viên bắt đầu huấn luyện chính. Không có lỗi chưa xử lý được phát hiện trong phạm vi kiểm tra này. Không khẳng định phần mềm không thể còn lỗi ở tình huống chưa thử.

| Phạm vi | Kết quả |
|---|---|
| Bước 1–6 | Tái tạo và đối chiếu toàn chuỗi; 43 unit test đạt |
| Dữ liệu nguồn | 12 file không đổi SHA-256; gần 19,9 triệu dòng được đếm lại độc lập |
| Gom giờ | 2.284.418 ô vùng–giờ của hai dịch vụ khớp phép đếm nguồn độc lập |
| Đặc trưng | Toàn bộ 86.860 dòng trước lọc lịch sử được đối chiếu lag/rolling |
| Tập dữ liệu và baseline | 18 file chia tập và 40 bảng baseline giữ nguyên giá trị |
| Bốn khung mô hình | 24 pipeline smoke: 4 thuật toán × 2 dịch vụ × 3 nhóm đặc trưng, 3 fold mỗi pipeline |
| Lưu kết quả | Nạp pipeline dự đoán khớp; điểm MAE/RMSE đối chiếu sklearn; cấu hình/code snapshot khớp hash |
| Grid chính | 23 tổ hợp hợp lệ, 69 fit CV + 4 refit trên dữ liệu giả nhỏ; không phải điểm chất lượng mô hình thật |
| Khả năng bàn giao | Bản sao không có raw chạy được từ thư mục làm việc khác |
| Nhánh lỗi | Baseline lệch hash bị từ chối trước fit, manifest failed, không sinh pipeline/CV dở |
| Tài liệu và mã nguồn | Kiểm tra cú pháp Python, lệnh README, tên tham số, hợp đồng đầu ra và nội dung tiếng Việt |
| Test tháng 6 | Chưa chấm điểm; truy cập test bị chặn trong 24 pipeline smoke |

## Điều chỉnh trong đợt cuối

- Mỗi run tự lưu run_configuration.json: grid đầy đủ, tham số estimator, nhóm đặc trưng và phiên bản thư viện.
- Mỗi run tự sao chép năm file mã nguồn vào Ma_nguon_lan_chay; lưu hash để truy vết sau khi thành viên sửa code.
- Kiểm tra baseline đồng bộ trước khi fit; từ chối kết quả nếu dữ liệu, baseline hoặc code đổi trong quá trình chạy.
- Cập nhật README cả bốn mô hình: bộ kết quả gồm tám file và thư mục mã nguồn; bổ sung các script kiểm tra bàn giao.
- Bộ thử bản sao dùng thư mục tạm trong outputs để tránh đường dẫn Temp bị ảo hóa khác nhau giữa tiến trình trên Windows. Kết quả chạy lại đạt.

## Quyết định bàn giao

Mỗi thành viên bắt đầu bằng README trong thư mục thuật toán, chạy smoke rồi grid chính, phân tích CV/validation và baseline, điền nhận xét. Không dùng Thu_chay làm kết quả chính. Bước này chưa tạo kết quả grid chính trên dữ liệu thật, chưa hoàn thành báo cáo/demo cuối kỳ và chưa đánh giá test cuối.

Giới hạn giữ nguyên: giả định nguồn đầy đủ khi điền 0; không có mã chuyến duy nhất; lag 24/168 tính theo giờ đã trôi qua; chỉ 10 vùng đã chọn mỗi dịch vụ. Chưa kiểm chứng cài môi trường mới trên Colab. Những giới hạn này không phải lỗi thực thi nhưng phải nêu đúng trong báo cáo.

Bằng chứng chi tiết: nghiệm thu JSON cùng thư mục và các receipt/log được dẫn trong đó. Gói giao có Chuan_bi_chung và Mo_hinh; raw không nằm trong gói, chỉ cần bổ sung nếu muốn chạy lại bước 1–2. Không chạy đồng thời các chương trình đang ghi cùng đầu ra.
