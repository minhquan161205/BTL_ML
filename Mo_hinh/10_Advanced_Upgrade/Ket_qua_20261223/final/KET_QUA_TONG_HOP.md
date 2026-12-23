# Kết quả nâng cấp hệ thống

Dự báo nhu cầu đón taxi đa bước theo khu vực bằng mô hình kết hợp và khoảng dự báo hiệu chỉnh theo thời gian

## Chốt phương án

- Giữ RF–Chronos50/50 cho dự báo một giờ: stacking chọn trên May chưa cải thiện June ở cả hai dịch vụ.
- Bổ sung dự báo trực tiếp sáu giờ với một cấu hình chung: Chronos-3 Mini direct 6h.
- Bổ sung khoảng dự báo80%/90% bằng lỗi đã quan sát trong336 giờ trước đó.
- Giữ nguyên bốn thuật toán của các thành viên và toàn bộ kết quả đối chứng. Map demo lịch sử đã triển khai thành tab riêng.

## So sánh một giờ, tháng6

| Mô hình | Yellow MAE | Yellow RMSE | Green MAE | Green RMSE |
|---|---:|---:|---:|---:|
| Linear | 21.0840 | 32.0162 | 1.8003 | 2.7821 |
| Ridge | 21.3063 | 31.4942 | 1.8240 | 2.7781 |
| Decision Tree | 22.9852 | 34.4571 | 1.8948 | 2.9948 |
| Random Forest | 19.7533 | 29.8903 | 1.7385 | 2.7009 |
| RF–Chronos 50/50 | 19.2285 | 29.1107 | 1.7035 | 2.6403 |

## Đa bước, tháng6

Cùng715 thời điểm xuất phát ×10 vùng =7.150 mẫu mỗi đích; 5 giờ cuối tháng bị loại ở mọi mô hình để sáu đích không vượt tháng. Không so điểm này trực tiếp với7.200 mẫu bảng một giờ.

| Dataset | Giờ đích | MAE | RMSE | Giảm MAE so lag168 |
|---|---:|---:|---:|---:|
| green | 1 | 1.7260 | 2.6857 | 30.60% |
| green | 3 | 1.7692 | 2.7843 | 29.04% |
| green | 6 | 1.8037 | 2.8589 | 27.89% |
| yellow | 1 | 19.7824 | 29.7761 | 41.62% |
| yellow | 3 | 21.5583 | 32.7673 | 36.52% |
| yellow | 6 | 22.5719 | 34.2993 | 34.01% |

## Khoảng dự báo tháng6

| Dataset | Danh nghĩa | Độ phủ đo được | Độ rộng TB |
|---|---:|---:|---:|
| yellow | 80% | 80.24% | 59.8643 |
| yellow | 90% | 90.40% | 86.1166 |
| green | 80% | 79.86% | 4.9500 |
| green | 90% | 90.19% | 6.9422 |

Độ phủ90% theo từng vùng yellow: từ88.61% tới92.08%; không đồng nhất tuyệt đối giữa các vùng. Chi tiết theo vùng và giờ: intervals/subgroup_coverage.csv.

Độ phủ90% theo từng vùng green: từ89.58% tới91.67%; không đồng nhất tuyệt đối giữa các vùng. Chi tiết theo vùng và giờ: intervals/subgroup_coverage.csv.

## Thiết kế và giới hạn

Jan–Apr huấn luyện; OOF mở rộng theo thời gian Feb–Apr cho meta; May chọn cấu hình chung theo MAE chuẩn hóa bằng lag168; June đánh giá sau khi khóa. Tất cả dữ liệu đích chỉ nằm trong6 tháng đầu2023. Đầu vào đa vùng chỉ lấy giờ trước thời điểm xuất phát; đồ thị tương quan chỉ học trên train. Các mạng TCN cố định/thích nghi là triển khai nhỏ lấy ý tưởng từ mô hình đồ thị–thời gian, không tự nhận là bản Graph WaveNet chính thức. Mạng có hai seed42/73, không chọn seed theo June.

Tháng6 đã được xem nhiều lần trong phát triển trước đó: đây là so sánh hồi cứu, chưa chứng minh tổng quát hóa sang thời gian mới. Chưa loại trừ dữ liệu NYC TLC trùng nguồn pretraining Chronos. Khoảng dự báo báo cáo độ phủ thực nghiệm, không có cam kết độ phủ có điều kiện cho từng giờ. Việc không thắng của một cấu hình không chứng minh cả họ thuật toán kém.

Bảng một giờ hiện được xác minh từ predictions, bao gồm Linear mới. Chạy lại checkpoint Linear vẫn cần sklearn1.7.0 riêng; môi trường web sklearn1.8.0 đọc kết quả không cần nạp checkpoint Linear.

## Đối chiếu yêu cầu môn học

Hai dataset Yellow/Green, bốn thuật toán đã học, baseline, chia theo thời gian, đánh giá MAE/RMSE và phân tích sai số vẫn được giữ. Điểm cộng có mô hình pretrained, kết hợp dự báo, đa bước và khoảng dự báo. Đã có tab map demo lịch sử; chưa có dữ liệu trực tiếp.

## File bàn giao

CSV tổng hợp, biểu đồ PNG, quyết định adoption.json và các bootstrap trong thư mục final. Các checkpoint, dự báo từng vùng–giờ, lựa chọn May, CV và giao thức nằm ở các thư mục cùng cấp. Web tích hợp mục thu gọn “Dự báo nhiều giờ và khoảng dự báo” trong tab So sánh; không thêm menu quy trình/nghiên cứu.

## Bổ sung sau rà soát toàn hệ thống

Linear/Ridge F2 dùng thời tiết giờ đích với giả định có nowcast/forecast; chưa có hồ sơ issue_time chứng minh đầu vào này đã có tại origin. Bảng tối ưu không bảo đảm cùng tập thông tin khả dụng; bảng cơ bản F1 là đối chiếu cùng đầu vào lịch sử. Hai CSV nguồn F2 hiện còn thiếu nên chưa tái tạo được từ nguồn, dù parquet và dự báo đã đầy đủ. Môi trường Linear1.7 chưa được nghiệm thu replay. Chi tiết tại RA_SOAT_HE_THONG.md ở gốc repo.

## Cập nhật sau tinh gọn

Số liệu giữ nguyên. Linear có bản xuất native1.8 khớp29.280 dự báo, không fit lại; F2 đã tái tạo được từ snapshot đầu vào đã lưu. CSV gốc và tính khả dụng thời tiết vẫn chưa được chứng minh. Weights08 không được chọn đã dọn, mọi bảng đối chứng và checkpoint được chọn còn giữ. Map đã chạy thực qua HTTP/CPU, không fit lại. Kiểm tra browser thật và dữ liệu ngoài mẫu còn để sau.
