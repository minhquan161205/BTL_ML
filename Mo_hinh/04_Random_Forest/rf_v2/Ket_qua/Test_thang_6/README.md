# Random Forest V2 · Kết quả test tháng 6/2023

**Trên 7.200 mẫu vùng–giờ của mỗi dịch vụ, RF V2 giảm MAE 41,96% với Yellow và 30,15% với Green** so với dự báo bằng số lượt cùng giờ tuần trước. Mỗi dự báo sử dụng lịch sử đã quan sát đến hết giờ ngay trước giờ đích.

| Dịch vụ | Dự báo | MAE | RMSE | R² | WAPE |
|---|---|---:|---:|---:|---:|
| Yellow | Cùng giờ tuần trước | 34,0319 | 52,6658 | 0,8357 | 19,07% |
| Yellow | **RF V2** | **19,7533** | **29,8903** | **0,9471** | **11,07%** |
| Green | Cùng giờ tuần trước | 2,4890 | 4,2077 | 0,7322 | 43,04% |
| Green | **RF V2** | **1,7385** | **2,7009** | **0,8897** | **30,06%** |

MAE và RMSE tính theo lượt đón mỗi vùng mỗi giờ. RMSE giảm lần lượt 43,25% và 35,81% so với baseline. R² đo phần biến thiên mà mô hình giải thích được. WAPE bằng tổng sai số tuyệt đối chia tổng số lượt thực tế, tính theo phần trăm. Green có quy mô nhỏ hơn và 20,5% mẫu bằng 0, nên dù MAE thấp, sai số so với tổng lượt thực tế vẫn lớn.

## Quy trình đánh giá

Dùng đúng hai pipeline của lượt `20261214T104804Z_3d7f77ea`. Mỗi dịch vụ học trên 27.110 dòng tháng 1–4, chọn tham số theo MAE trung bình của ba fold thời gian. Tháng 5 có 7.440 dòng validation. Tháng 6 có 720 giờ liên tiếp, mỗi giờ đủ 10 vùng, theo giờ New York. Giữ nguyên 240 cây, cấu hình và dữ liệu huấn luyện khi chấm.

| Dịch vụ | MAE CV | MAE tháng 5 | MAE tháng 6 | Thay đổi so với tháng 5 | Kích thước pipeline |
|---|---:|---:|---:|---:|---:|
| Yellow | 18,4568 | 19,4451 | 19,7533 | +0,3082 | 41,2 MB |
| Green | 1,7860 | 1,7866 | 1,7385 | −0,0481 | 28,8 MB |

Pipeline cần lịch sử ngay sau train. Chương trình ghép 14.640 dòng F1 tháng 5–6 theo thời gian và vùng, dự báo một bước mỗi giờ và chỉ chấm 7.200 dòng cuối. Nhãn tháng 5 và tháng 6 không tham gia huấn luyện. Kiểm tra toàn bộ dự báo tháng 5 khớp lượt gốc và dự báo giờ đầu, tuần đầu tháng 6 khớp khi cắt ngắn chuỗi đầu vào. Mô hình không sử dụng thông tin thời tiết. Bảng test chỉ đo chất lượng trong một tháng, trên các vùng đã chọn.

## Sai số tập trung ở đâu?

![MAE từng giờ và từng vùng so với baseline](mae.png)

RF V2 giảm MAE ở từng vùng trong 10 vùng và từng khung giờ trong 24 giờ của cả hai dịch vụ khi tổng hợp riêng theo mỗi chiều. Mỗi vùng có 720 mẫu và mỗi giờ trong ngày có 300 mẫu. Điều này vẫn cho phép có từng thời điểm baseline dự báo sát hơn.

- **Yellow** có MAE cao nhất ở vùng 132 (30,91 lượt) và vào 22 giờ (33,57 lượt). Sai số lớn nhất xảy ra ở vùng 236 lúc 18 giờ ngày 02/06. RF dự báo 410,57 lượt trong khi thực tế có 593 lượt.
- **Green** có MAE cao nhất ở vùng 74 (3,49 lượt) và vào 18 giờ (3,08 lượt). Lúc 18 giờ ngày 11/06 ở vùng 74, mô hình dự báo 40,74 lượt so với 67 lượt thực tế.

![Thực tế và dự báo trong ba ngày đầu tháng tại hai vùng có MAE cao nhất mỗi dịch vụ](forecast.png)

### Ảnh hưởng của mức nhu cầu

Chia theo tứ phân vị của số lượt thực tế trong từng dịch vụ để phân tích sau khi chấm. Nhóm thấp gồm giá trị đến Q1, nhóm cao gồm giá trị lớn hơn Q3. Các giá trị bằng nhau ở cùng nhóm. Sai số có dấu bằng dự báo trừ thực tế.

| Dịch vụ | Lượt thực tế mỗi giờ | Số mẫu | MAE RF | MAE baseline | Sai số có dấu trung bình |
|---|---:|---:|---:|---:|---:|
| Yellow | 0–56 | 1.804 | 5,32 | 7,35 | +0,89 |
| Yellow | 57–258 | 3.596 | 20,71 | 35,45 | +5,15 |
| Yellow | 259–693 | 1.800 | 32,31 | 57,94 | −11,55 |
| Green | 0–1 | 2.460 | 0,65 | 0,89 | +0,44 |
| Green | 2–7 | 3.046 | 1,57 | 2,21 | +0,07 |
| Green | 8–67 | 1.694 | 3,62 | 5,32 | −1,55 |

Trung bình toàn tháng, mô hình dự báo thiếu 0,09 lượt cho Yellow và 0,18 lượt cho Green. Trong nhóm nhu cầu cao, mức thiếu tăng lên 11,55 và 1,55 lượt. Nếu dùng để bố trí xe, cần lưu ý rủi ro thiếu xe vào giờ đông khách. Các nhóm trên được xác định bằng giá trị thực tế sau dự báo, nên không dùng làm quy tắc điều chỉnh dự báo.

## Tệp bàn giao

- [Bảng điểm](metrics.csv) và [phân tích theo vùng, giờ, mức nhu cầu](errors.csv).
- Dự báo [Yellow](yellow_test.parquet) và [Green](green_test.parquet) có khóa, nhãn, dự báo thô, dự báo đã chặn âm, sai số và baseline.
- [Biên nhận test](manifest.json) ghi mã lượt train, các kiểm tra và SHA-256 của đầu vào. Biên nhận gốc ở [Yellow](../Yellow/20261214T104804Z_3d7f77ea/) và [Green](../Green/20261214T104804Z_3d7f77ea/) ghi `test_evaluated=false` vì lượt huấn luyện chỉ chấm validation. Mỗi thư mục gốc giữ cả pipeline, mã nguồn, CV và dự báo tháng 5.

Từ thư mục gốc, cài thư viện theo `requirements.txt` và chạy:

```powershell
python -B -X utf8 Mo_hinh/04_Random_Forest/rf_v2/evaluate_june.py
python -B -X utf8 Mo_hinh/04_Random_Forest/rf_v2/plot_june.py
```

Lệnh đầu nạp lại mô hình, tính dự báo và đối chiếu với bảng điểm cùng tệp đã lưu. Dùng `--output <thu_muc_moi>` để tạo bản kết quả riêng. Lệnh thứ hai vẽ lại hai hình từ bộ kết quả chuẩn. Môi trường kiểm chứng dùng Python 3.13.5 và scikit-learn 1.8.0.
