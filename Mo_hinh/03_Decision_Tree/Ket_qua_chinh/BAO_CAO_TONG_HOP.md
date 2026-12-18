# Tổng hợp Decision Tree — R2 dùng F1 gốc

**Phạm vi: tháng 1–6/2023.** Train tháng 1–4, CV mở rộng bên trong train; validation tháng 5; test tháng 6.
Một phiên bản R2 F1 gốc cho cả Yellow và Green, mỗi bộ huấn luyện một cây riêng. Mô hình cuối giữ nguyên; không fit lại hoặc tìm tham số trong lệnh tổng hợp.

## Kết quả

| Dataset | Tháng | Vai trò | Số mẫu | R2 MAE | R2 RMSE | Cây gốc MAE | Baseline MAE |
|---|---:|---|---:|---:|---:|---:|---:|
| yellow | 5 | Validation | 7440 | 22.616167 | 34.171299 | 26.106207 | 30.768817 |
| yellow | 6 | Test (đã từng xem) | 7200 | 22.985156 | 34.457104 | 26.864470 | 34.031944 |
| green | 5 | Validation | 7440 | 1.939493 | 3.065242 | 2.078386 | 2.436828 |
| green | 6 | Test (đã từng xem) | 7200 | 1.894822 | 2.994844 | 2.086135 | 2.489028 |

## Độ ổn định

Tháng 2–4 dùng các mô hình fit trên quá khứ của từng fold CV; tháng 5–6 dùng nguyên mô hình cuối học tháng 1–4. Không so trực tiếp điểm khác dataset để xếp hạng.

| Dataset | CV MAE trung bình ± độ lệch chuẩn | Thay đổi MAE tháng 5 sang 6 |
|---|---:|---:|
| yellow | 21.817202 ± 0.482496 | +1.63% |
| green | 2.002671 ± 0.067714 | -2.30% |

Chi tiết theo vùng và giờ trong stability_by_zone.csv và stability_by_hour.csv; các mẫu sai nhiều nhất trong largest_errors.csv.

## Cách mở rộng

- Giữ nguyên 9 đặc trưng F1, chỉ one-hot zone_id: 18 cột sau mã hóa cho 10 vùng. Không tạo chênh lệch, tỷ lệ, sin/cos hoặc trung bình bổ sung.
- Mức nền cố định: b = 0.5 × lag_1 + 0.25 × lag_24 + 0.25 × lag_168.
- Một cây CART học sqrt(y + 0.25) − sqrt(b + 0.25).
- Co giá trị lá về nút cha: (n × giá trị lá + 60 × giá trị nút cha) / (n + 60).
- Cộng phần dư vào căn mức nền, chặn âm, bình phương, trừ 0.25 và chặn âm về 0. Không làm tròn.
- Yellow: max_depth=12; Green: max_depth=10; cả hai min_samples_leaf=50, leaf_prior=60. Cùng phương pháp, tham số chọn riêng bằng CV.
- Vẫn một cây, không dùng GBDT/Forest hay mô hình tuyến tính ở lá.
- Đổi sang F1 gốc theo yêu cầu người dùng sau so sánh CV/tháng 5; giữ mọi siêu tham số, không chọn theo điểm test. Bản 34 cột được lưu sao phục hồi; bằng chứng nằm trong evidence/F1_ablation_*.csv.

## Giới hạn đánh giá

Tháng 5 đã dùng nhiều lần để phát triển; tháng 6 đã được xem trong quá trình trước. Vì vậy điểm tháng 6 là đánh giá trên tập test theo cách chia chung, nhưng không thể tuyên bố là kiểm chứng độc lập hoàn toàn chưa từng xem. Không bổ sung dữ liệu ngoài sáu tháng để khắc phục và không chọn lại tham số từ test.
Chỉ đánh giá 10 vùng đã chọn từ tháng 1, dự báo cuốn chiếu một giờ bằng lịch sử đã quan sát. Không suy rộng thành dự báo toàn NYC hoặc dự báo nhiều bước không có dữ liệu cập nhật.

## File và lệnh cần dùng

- models/: hai R2 và hai cây gốc đối chứng; evidence/: kết quả CV/thử nghiệm và lý do chọn bản chung.
- cau_hinh_chot.json: cấu hình hiện tại; các đường dẫn nguồn cũ là xuất xứ trong bản sao lưu.
- predictions/, metrics.csv: nhãn, khóa, dự đoán và điểm có thể kiểm chứng.

```powershell
python -X utf8 Mo_hinh/03_Decision_Tree/finalize_r2.py
python -X utf8 Mo_hinh/03_Decision_Tree/verify_final.py
python -X utf8 -m unittest discover -s Mo_hinh/03_Decision_Tree -p test_r2_final.py -v
```

![MAE theo tháng](figures/monthly_stability.png)
![MAE theo vùng](figures/zone_stability.png)
![MAE theo giờ](figures/hour_stability.png)
![Hai tầng chia đầu của cây](figures/tree_top_levels.png)

## Dọn dẹp

Đã gỡ dữ liệu ngoài phạm vi và mã xử lý đi kèm, dọn các lượt smoke/cache và đầu ra kiểm tra trùng. Giữ mô hình gốc, mô hình mở rộng, bằng chứng thử nghiệm và dữ liệu chung. Biên nhận khôi phục hiện tại nằm trong scope_cleanup_receipt.json; bản sao lưu được kiểm tra CRC và SHA256 trước khi xóa.
