# Thử nghiệm Chronos-3 Mini

**Đã chạy suy luận thật trên CPU, hoàn thành ngày 22/12/2026.**
Dùng `chronos-forecasting==3.0.0` và checkpoint chính thức `amazon/chronos-3-mini`.
Đã chấm đủ sáu cấu hình trên May, khóa 672 giờ + `joint_zones`, rồi chấm June.
Kết quả và dự đoán nằm trong `Ket_qua_thuc_20261222/`, manifest `completed`.

| June | MAE | RMSE |
|---|---:|---:|
| Yellow | 19.818569 | 29.820609 |
| Green | 1.727504 | 2.686420 |

So với RF V2, MAE Yellow hơi cao hơn, Green thấp hơn khoảng 0,63%. Không có
cải thiện lớn đồng đều trên cả hai dịch vụ. Kiểm tra batch isolation đã đạt:
thay đổi các origin sau không làm đổi dự báo tại origin trước.

Lượt đầu từng bị chặn bởi DNS; sau đó tải được wheel/checkpoint từ nguồn
chính thức. Dấu vết lượt thất bại cũ được giữ riêng, không phải kết quả cuối.
Bốn mô hình chính không bị sửa. Xem [báo cáo tổng hợp](../07_Strong_Models/Tong_hop_20261222/BAO_CAO_TONG_HOP.md).
Nguồn tải, phiên bản và SHA-256 nằm trong `../07_Strong_Models/download_manifest.json`.

## Giao thức đã thực thi

- Yellow/Green riêng, 10 vùng mỗi dịch vụ; chỉ tháng 1–6/2023.
- Zero-shot, không fit/fine-tune. Dự báo một giờ kế tiếp bằng lịch sử thực tế
  đã quan sát, tương tự giao thức rolling của hệ thống chính.
- Thử 168/336/672 giờ lịch sử, mỗi cửa sổ theo từng vùng độc lập hoặc nhóm
  10 vùng cùng thời điểm. Tổng 6 cấu hình chung cho hai dịch vụ.
- Chỉ tháng 5 dùng chọn cấu hình theo trung bình MAE chuẩn hóa với baseline
  lag_168 của hai dịch vụ. Khóa cấu hình trước khi runner mở bảng tháng 6.
- Context không chứa nhãn tại giờ dự báo hoặc giờ tương lai. `cross_learning=False`
  để các origin khác nhau không chia sẻ thông tin trong batch.
- Dùng q0.5 làm dự báo điểm, chặn âm, không làm tròn (`snap_integers=False`).
  Lưu thêm q0.1/q0.9, độ bao phủ thực nghiệm và độ rộng; không coi dải 80%
  là đã được hiệu chuẩn chỉ vì mô hình trả ra hai phân vị.
- Tắt `context_upsampling` để giới hạn chi phí; giữ symmetric averaging.
  Cấu hình tốc độ này được cố định trước khi chấm, không điều chỉnh theo test.
- So sánh MAE/RMSE và thời gian suy luận với bảng tham chiếu hiện có. Linear
  tháng 6 chỉ có ảnh nên chưa đưa số đọc từ ảnh vào bảng điểm máy tính.

**Giới hạn quan trọng:** danh sách dữ liệu pretraining của Chronos-3 có NYC TLC
và Taxi. Chưa xác minh trùng chính xác với Yellow/Green năm 2023. Vì thế ngay cả
khi điểm tốt, chỉ báo cáo kết quả ứng dụng mô hình pretrained; không khẳng định
đây là zero-shot trên dữ liệu chắc chắn chưa từng được nhìn thấy.

## Chạy trên máy có Internet hoặc Colab

Từ gốc repo, tạo bộ dữ liệu đầu vào ở một thư mục mới:

```powershell
python -B Mo_hinh/05_Chronos_3_Mini/benchmark_chronos3.py prepare --output outputs/chronos3_inputs
```

Cài riêng môi trường cho thử nghiệm, giữ môi trường chính:

```text
pip install "chronos-forecasting>=3.0,<4" pandas pyarrow numpy
python benchmark_chronos3.py run --input data --output results --device auto
```

`data/` là bộ sáu bảng đã chuẩn bị. Dùng `--device cpu` hoặc `cuda` khi cần.
Có thể dùng `--model-path <thu_muc_checkpoint_da_tai>` để nạp offline. Thư mục
output phải chưa tồn tại. Dùng notebook trong gói ZIP để chạy trên Colab.
Không có lời gọi dịch vụ tính phí/AWS, không cần gửi dữ liệu taxi lên API dự báo.

Đầu ra thành công gồm `validation_search.csv`, `selected_configuration.json`,
hai bảng test Parquet, các dự đoán validation, `comparison.csv` và `manifest.json`
với `status=completed`. Nếu thiếu thư viện/checkpoint sẽ ghi `blocked`/`failed`,
không tạo bảng điểm giả. Quá trình chọn cấu hình đầy đủ có thể chạy lâu trên CPU.

Kiểm tra giao thức:

```powershell
python -B -m unittest discover -s Mo_hinh/05_Chronos_3_Mini -p test_protocol.py -v
```

## Nguồn

- https://huggingface.co/amazon/chronos-3-mini
- https://amazon-science.github.io/chronos-forecasting/latest/chronos-3/api-pipeline/
- https://huggingface.co/amazon/chronos-3-mini/blob/main/TRAINING_DATA.md
