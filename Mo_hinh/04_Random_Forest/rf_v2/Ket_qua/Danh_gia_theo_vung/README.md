# Đánh giá RF V2 theo từng vùng

Bảng này mô tả các dự báo đã khóa của lượt 20261214T104804Z_3d7f77ea. Không fit, tìm tham số, chọn mô hình theo vùng hoặc điều chỉnh sau khi xem test. Điểm tổng và mô hình gốc được giữ nguyên.

Đã đối chiếu khóa vùng–giờ và nhãn với dữ liệu validation tháng 5 và test tháng 6 trước khi tính. Có 40 dòng kết quả, mỗi dòng tương ứng một dịch vụ, một tập đánh giá và một vùng.

## R² tổng và R² theo vùng

R² tổng dùng trung bình của cả dịch vụ làm mốc so sánh. R² theo vùng dùng trung bình riêng của vùng. Quy mô nhu cầu giữa các vùng khác nhau nên hai cách tổng hợp có thể cho kết quả khác đáng kể. R2_zone_mean là trung bình không trọng số của R² theo vùng.

| Dịch vụ | Tập | R² tổng | Trung bình R² theo vùng |
|---|---|---:|---:|
| Yellow | validation | 0.9513 | 0.9384 |
| Yellow | test | 0.9471 | 0.9355 |
| Green | validation | 0.8869 | 0.6813 |
| Green | test | 0.8897 | 0.6593 |

## Từng vùng trên test tháng 6

| Dịch vụ | Vùng | Số mẫu | MAE | RMSE | R² | WAPE (%) |
|---|---:|---:|---:|---:|---:|---:|
| Yellow | 132 | 720 | 30.9075 | 41.6804 | 0.9143 | 12.34 |
| Yellow | 138 | 720 | 27.4708 | 41.9492 | 0.8785 | 16.51 |
| Yellow | 142 | 720 | 18.9883 | 29.5450 | 0.9138 | 12.89 |
| Yellow | 161 | 720 | 20.6604 | 31.0102 | 0.9657 | 9.83 |
| Yellow | 162 | 720 | 15.2268 | 22.3542 | 0.9586 | 9.38 |
| Yellow | 170 | 720 | 13.0878 | 18.2029 | 0.9579 | 9.41 |
| Yellow | 186 | 720 | 18.5758 | 26.9033 | 0.8955 | 12.15 |
| Yellow | 230 | 720 | 16.0965 | 23.0193 | 0.9332 | 10.73 |
| Yellow | 236 | 720 | 17.4051 | 26.6193 | 0.9687 | 9.19 |
| Yellow | 237 | 720 | 19.1140 | 28.4512 | 0.9692 | 8.84 |
| Green | 7 | 720 | 1.2614 | 1.7483 | 0.3602 | 52.44 |
| Green | 41 | 720 | 1.6990 | 2.3438 | 0.6469 | 35.21 |
| Green | 43 | 720 | 1.3853 | 2.1918 | 0.7679 | 38.98 |
| Green | 74 | 720 | 3.4910 | 5.1219 | 0.8795 | 19.01 |
| Green | 75 | 720 | 2.4613 | 3.5070 | 0.8901 | 21.75 |
| Green | 82 | 720 | 1.5249 | 2.1519 | 0.5924 | 44.65 |
| Green | 95 | 720 | 1.6671 | 2.2798 | 0.6334 | 34.20 |
| Green | 97 | 720 | 1.1803 | 1.8464 | 0.6619 | 41.82 |
| Green | 166 | 720 | 1.6516 | 2.3616 | 0.5564 | 41.75 |
| Green | 244 | 720 | 1.0631 | 1.4988 | 0.6041 | 46.11 |

Green vùng 7 có R² test khoảng 0,3602, trong khi R² tổng đạt 0,8897. Cần đọc chất lượng từng vùng cùng mức sai số tuyệt đối. WAPE dễ cao ở vùng ít lượt đón. Các số liệu này phục vụ mô tả hạn chế, không làm căn cứ chọn lại tham số hoặc sửa dự báo trên tháng 6.

## Định nghĩa và kiểm chứng

- MAE, RMSE tính theo lượt đón mỗi vùng mỗi giờ.
- WAPE bằng tổng sai số tuyệt đối chia tổng số lượt thực tế, nhân 100.
- R² được ghi NaN khi target hằng. WAPE được ghi NaN khi tổng target bằng 0. Phần trăm giảm MAE được ghi NaN khi baseline MAE bằng 0.
- by_zone.csv có cả validation và test cùng baseline MAE theo vùng. summary.csv giữ R² tổng, trung bình R² theo vùng, số vùng có R² xác định và trung bình MAE theo vùng.
- manifest.json ghi hash dữ liệu, dự báo và mã tạo báo cáo. Chạy lại sẽ đối chiếu bộ hiện có. Khi nguồn hoặc code thay đổi, dùng thư mục mới qua --output.
- Không có raw trên máy để xác nhận độc lập toàn bộ nhãn. Báo cáo dùng dữ liệu đã chia, giữ nguyên giả định về các giờ được gán 0 của dự án.

Chạy từ thư mục gốc:

    python -B -X utf8 Mo_hinh/04_Random_Forest/rf_v2/report_by_zone.py

Bổ sung này cải thiện khả năng đọc và kiểm chứng kết quả. Không đưa ra tuyên bố mô hình dự báo tốt hơn bản đã chốt.
