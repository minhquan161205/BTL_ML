# Bước 4 — Tạo đặc trưng

Đã tạo riêng cho hai dataset, giữ đúng các vùng bước 3. Mỗi dòng tại t dự báo số lượt trong [t,t+1 giờ); tất cả số đếm đầu vào thuộc các giờ kết thúc trước hoặc tại t.

| Cột đầu vào X | Ý nghĩa |
|---|---|
| zone_id | Danh mục khu vực, không phải tọa độ hay khoảng cách |
| hour | Giờ địa phương New York, 0–23 |
| day_of_week | Thứ Hai=0 đến Chủ nhật=6 |
| is_weekend | Thứ Bảy/Chủ nhật=1, ngày còn lại=0 |
| lag_1, lag_2 | Số lượt 1 và 2 giờ thực trước t |
| lag_24, lag_168 | Số lượt 24 và 168 giờ thực trước t |
| rolling_mean_24 | Trung bình số lượt trong 24 giờ thực trước t, không bao gồm giờ mục tiêu |

Nhãn y là pickup_count. Các cột service_type, target_hour dùng định danh/chia tập; quality_flag, history_ready, sample_usable phục vụ kiểm tra/lọc, KHÔNG đưa vào X.

## Kết quả thực tế cho mỗi dataset

- Trước tạo đặc trưng: 43.430 dòng.
- Chưa đủ lịch sử 168 giờ: 1.680 dòng, lưu riêng, không điền lag thiếu bằng 0.
- Đủ đặc trưng và nhãn: 41.750 dòng.
- Theo tháng: T1=5.760; T2=6.720; T3=7.430; T4=7.200; T5=7.440; T6=7.200.
- Khi bước 5 chia theo kế hoạch: train T1–4=27.110; validation T5=7.440; test T6=7.200. Bước 4 chưa thực hiện chia tập.

## Nhóm đặc trưng để thực nghiệm

- F0: 4 biến vùng/lịch.
- F_lag: F0 + 4 độ trễ, tổng 8 biến.
- F1: F_lag + rolling_mean_24, tổng 9 biến.
- Tất cả nhóm dùng chung features_ready; không để F0 được chấm trên nhiều giờ hơn F1.
- Đây là số biến trước mã hóa; số cột sau one-hot sẽ lớn hơn.

## Kiểm chứng và giới hạn

Sau rà soát đã chạy đạt 10 ca kiểm thử: tính tay lag/rolling qua nhiều vùng/dịch vụ và đầu vào đảo thứ tự; thay nhãn hiện tại/tương lai không đổi X hiện tại/quá khứ; dự báo khi nhãn mục tiêu chưa biết; giữ thiếu lịch sử và chặn lỗ hổng/khóa trùng; DST; số 0 là lịch sử hợp lệ; UTC/us so với New York/ns; kiểu dữ liệu sai; lý do loại mẫu; metadata sai và thiếu file không ghi dở. Dữ liệu thật được đối chiếu thêm trên 80 mẫu tại các lát lịch sử đầu kỳ, quanh DST và tháng 6.

rolling dùng shift(1) trước rolling(24). Tính nhóm theo cả service_type và zone_id. Code không fit bất cứ tham số thống kê toàn tập nào: encoder/scaler sẽ nằm trong pipeline bước 5 và chỉ fit train mỗi fold.

Lưu ý: lag_24/168 là giờ thực, không mặc định gọi là cùng giờ đồng hồ hôm trước/tuần trước. Khi đi qua DST, hai nghĩa có thể khác. Baseline bước 6 phải dùng đúng cách gọi hoặc có phép tra lịch riêng nếu làm thêm baseline cùng giờ địa phương.

File này phục vụ đánh giá cuốn chiếu một bước: sau khi một giờ kết thúc, nhãn của giờ đó trở thành lịch sử cho dự báo kế tiếp. Không diễn giải là dự báo toàn bộ tháng chỉ bằng lịch sử trước đầu tháng.

## Đầu ra

Trong Ket_qua: features_all, features_ready và excluded_samples cho mỗi loại taxi; CSV 5 mẫu thật; feature_schema.json chứa danh sách cột và quy ước.

excluded_samples có thêm nhãn/cờ và exclusion_reason: missing_history, missing_target hoặc missing_history_and_target. Dữ liệu thật hiện có 1.680 mẫu mỗi bộ đều thuộc missing_history. Việc bổ sung lý do không thay đổi hai bảng features_all/ready hoặc nhóm đặc trưng.

Tiếp theo: bước 5 đọc hai bảng features_ready cùng schema, chia tập/CV và tạo tiền xử lý dùng chung. Hai bộ cùng cấu trúc đặc trưng nhưng giá trị và danh sách vùng khác nhau.
