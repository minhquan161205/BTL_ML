# Rà soát bước 5 — Chia tập và tiền xử lý

Đã đọc split_data.py, preprocessing.py, các kiểm thử/kiểm chứng và tài liệu; đối chiếu 18 Parquet, danh mục CSV, manifest, schema và đầu vào bước 4.

## Kết luận

Chia tập theo target_hour của New York, không shuffle: train tháng 1–4, validation tháng 5, test tháng 6. CV chỉ trong train, theo ba cửa sổ mở rộng. Hai bộ tách riêng và các vùng cùng giờ thuộc cùng phần. Không phát hiện sai mẫu hoặc rò rỉ do cách chia hiện tại. Factory tiền xử lý chưa fit; sklearn Pipeline học lại tiền xử lý trên train mỗi fold.

## Điểm đã sửa/bổ sung

| Khối | Trước rà soát | Sau rà soát |
|---|---|---|
| Cờ ready | all() có thể bỏ qua NA trong nullable boolean | Kiểm tra kiểu bool, không-null và toàn bộ True |
| Hợp đồng dữ liệu | Hai module kiểm tra schema ở mức khác nhau | Khớp chính xác tên/thứ tự nhóm biến, khóa, cột đầu ra, múi giờ; có test đối chiếu cả hai |
| Dữ liệu đầu vào | Chưa kiểm tra lại calendar/cờ chất lượng sau bước 4 | Kiểm tra lịch với timestamp, vùng nguyên hợp lệ, nhãn thực/số, trạng thái observed/zero đúng số đếm |
| CV | Chủ yếu kiểm tra timestamp | Chặn thiếu khóa, trùng khóa, trộn dịch vụ và thiếu vùng ở một giờ |
| Metadata | Có thể set() che mã vùng lặp | Kiểm tra danh sách nguyên duy nhất, số vùng/số mẫu khớp schema bước 4 |
| Tài liệu đầu ra | README/config tạo riêng có thể cũ khi chạy lại | Sinh lại README từng thư mục từ manifest, config từ môi trường, copy danh sách vùng |
| Tái lập | Đường dẫn danh sách vùng mặc định cố định | Có --selection tùy chọn; bản đóng gói vẫn đọc tập và tạo pipeline độc lập được |

## Kiểm thử và dữ liệu thực

11 ca unit test đạt, gồm kiểm thử sklearn cross_validate với DummyRegressor để xác nhận scaler ở từng estimator trả về chỉ học từ train của đúng fold. Dummy chỉ dùng kiểm tra cơ chế, không phải mô hình dự án được huấn luyện.

Sau khi cập nhật, đã chạy toàn bộ 30 ca kiểm thử bước 1–5 và đều đạt. Log: kiem_thu_sau_ra_soat_buoc_5.log.

Đã tái tạo 18 Parquet và đối chiếu chính xác với bản trước sửa: giá trị, số dòng, khóa và ranh giới không đổi. Hash hai nguồn features_ready bước 4 giữ nguyên. Bản copy danh sách vùng khớp bước 3. Các file chính ghép lại bằng đúng dữ liệu bước 4; CV xuất file khớp vị trí từ get_cv_indices.

| Phần mỗi dataset | Số mẫu |
|---|---:|
| Train | 27.110 |
| Validation | 7.440 |
| Test | 7.200 |
| CV1 train / validation | 5.760 / 6.720 |
| CV2 train / validation | 12.480 / 7.430 |
| CV3 train / validation | 19.910 / 7.200 |

Tiền xử lý kiểm chứng trên dữ liệu thật: scaler.mean_ bằng mean train fold, transform validation không đổi mean_; danh mục OHE chỉ từ train; nhánh tree giữ nguyên 5 biến số; F0 không tạo scaler numeric. Không lưu transformer đã fit để tái sử dụng sai cho CV.

## Dùng tiếp

Đọc từng file bằng load_split để lấy X/y/khóa; get_cv_indices nhận chính train_frame cùng thứ tự với X/y. Dùng make_model_pipeline để gắn tiền xử lý và thuật toán. Không fit scaler toàn train rồi đem ma trận đó vào CV. Không dùng test tháng 6 chọn tham số/đặc trưng. Bước 6 chưa thực hiện và chưa có độ chính xác mô hình.

Chứng cứ: ra_soat_buoc_5.json, kiem_chung_buoc_5.json và test_buoc_5.py. Giới hạn nguồn, cách điền 0, chọn vùng và định nghĩa lag vẫn giữ theo các bước trước.
