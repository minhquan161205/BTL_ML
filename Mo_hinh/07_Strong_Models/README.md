# Thử nghiệm mô hình mạnh và tổng hợp kết quả

Nhánh thí nghiệm độc lập cho dự báo số lượt đón taxi giờ kế tiếp. Không thay
checkpoint hay mã nguồn của bốn mô hình chính. Chỉ sử dụng tháng 1–6/2023.

**Đã hoàn thành:** 45 cấu hình gồm 27 mô hình đơn và 18 tổ hợp, thêm RF V2
làm đối chứng. Phương án được chọn chung bằng May là **0,5 RF V2 + 0,5
Chronos-3 Mini**, với Chronos dùng lịch sử 672 giờ và nhóm 10 vùng.

| Phương án | June Yellow MAE | June Green MAE |
|---|---:|---:|
| RF V2 | 19.753303 | 1.738495 |
| RF V2 + Chronos, 50/50 | 19.228467 | 1.703480 |
| Giảm MAE | 2.657% | 2.014% |

TabM seasonal đứng đầu nhóm mô hình đơn theo May nhưng không vượt RF về
MAE June. CatBoost giảm MAE June nhẹ trên cả hai dịch vụ. Không đổi lựa chọn
đã khóa bằng cách nhìn thứ hạng June.

Chronos có NYC TLC/Taxi trong danh sách nguồn pretraining, chưa xác minh
trùng chính xác dữ liệu năm 2023. Vì vậy không chứng nhận phép so sánh này
là đánh giá hoàn toàn sạch trùng dữ liệu pretrained. June cũng đã được xem
ở những vòng phát triển trước.

## Phạm vi

- 12 cấu hình từ thư viện chính thức: LightGBM, XGBoost, CatBoost và TabM.
- Kết hợp với 9 cấu hình ở phần 06 và 6 cấu hình Chronos-3 Mini ở phần 05.
- Thử thêm 18 tổ hợp RF V2 với một đại diện khác, trọng số 0,25/0,5/0,75.
  Đây là ensemble đơn giản, không phải một kiến trúc mới.
- Chưa chạy TabPFN-3.5, Mitra-v2 hay tất cả foundation model lớn. Không gọi
  đây là kết quả của mọi mô hình mạnh nhất hiện có.

TabM tại đây dùng `tabm==0.0.3` chính thức, khác mạng BatchEnsemble tự triển
khai trong phần 06. Các biến thể seasonal học phần sai lệch so với lịch sử
tuần bằng những đặc trưng tạo nhân quả từ dữ liệu đã quan sát. Đây không còn
là so sánh chỉ riêng thuật toán trên đúng 9 cột; các bản F1 được thử riêng.

## Giao thức

Huấn luyện tháng 1–4, ba fold theo thời gian trong tập train; tháng 5 chọn
cấu hình bằng trung bình MAE chia MAE baseline lag_168 của hai dịch vụ.
Một cấu hình và một bộ trọng số chung cho cả Yellow lẫn Green; mô hình học
riêng trên từng dịch vụ. Không early stopping hoặc huấn luyện lại trên May.
Đại diện mỗi họ được khóa trước khi mở June. Dự báo rolling một giờ sử dụng
lịch sử thực tế đã quan sát, không phải dự báo liên tục cả tháng không nhận
thêm dữ liệu.

June đã được xem trong những vòng phát triển trước. Kết quả hiện tại có ích
cho so sánh nội bộ nhưng không phải holdout chưa từng nhìn thấy của toàn bộ
quá trình nghiên cứu. Điểm June không dùng để đổi lựa chọn ở lượt này.

## Đầu ra

- `Ket_qua_20261222/`: 72 lượt fit CV, 24 checkpoint fit trên train, 24 bảng
  dự đoán May và 8 bảng June của bốn đại diện đã khóa; manifest và tham số.
- `Ket_qua_blend_20261222/`: 36 dòng May của 18 tổ hợp, trọng số đã khóa,
  bốn bảng dự đoán May/June, không huấn luyện thêm.
- `Tong_hop_20261222/BAO_CAO_TONG_HOP.md`: kết quả và giới hạn.
- `Tong_hop_20261222/`: bảng xếp hạng May, bảng June, biểu đồ PNG/SVG,
  kiểm chứng tái tạo dự đoán, `training_costs.csv` và phân tích bootstrap
  theo block thời gian. Thời gian CPU được ghi khi có các tiến trình chạy
  đồng thời, không dùng làm thí nghiệm so tốc độ có kiểm soát.

Kết quả, checkpoint và bảng dự đoán được giữ trong repo để có thể push.
Wheel, dependency tạm và checkpoint gốc tải về ở `outputs/` được gitignore.
`download_manifest.json` lưu nguồn chính thức, phiên bản và SHA-256.

## Chạy lại

Dùng môi trường Python riêng có các thư viện trong `requirements_experiment.txt`.
Môi trường của phiên thử nghiệm cài thêm thư viện vào `outputs/modern_model_deps`,
không sửa thư viện của hệ thống chính. Từ gốc repo:

```powershell
# Dùng thư mục mới để không ghi đè bằng chứng đã lưu.
python -B -X utf8 Mo_hinh/07_Strong_Models/run_strong_benchmark.py --output outputs/strong_rerun

# Các lệnh dưới đối chiếu kết quả ở những thư mục ngày 20261222 đã cố định.
# Blend chỉ chạy một lần, khi cả lượt 05 và 07 đã completed.
python -B -X utf8 Mo_hinh/07_Strong_Models/blend_predictions.py
python -B -X utf8 Mo_hinh/07_Strong_Models/verify_and_summarize.py
python -B -X utf8 Mo_hinh/07_Strong_Models/assess_gain.py
```

Kiểm chứng nạp lại checkpoint, đối chiếu khóa thời gian/khu vực, nhãn và dự
đoán, tính lại MAE/RMSE. Không fit lại mô hình trong bước kiểm chứng.
`verify_and_summarize.py` tạo lại báo cáo; chạy `assess_gain.py` sau đó để
bổ sung phần bất định. Bootstrap là phân tích tham dò trên một tháng, không
chứng minh mô hình sẽ tổng quát tốt hơn trong tương lai.

Playwright được yêu cầu để thay điều khiển trình duyệt, nhưng phiên chạy này
không có MCP Playwright khả dụng. Không dùng bộ điều khiển khác sau yêu cầu đó;
toàn bộ lượt tiếp tục chạy bằng Python trên máy.
