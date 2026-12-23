> Cập nhật tinh gọn23/12/2026: đã xóa weights/trace ứng viên không được chọn. Giữ tất cả bảng điểm/dự báo/CV và checkpoint các mô hình đã chọn để so June, cả hai seed. cleanup_inventory.json liệt kê chính xác. Biên nhận verify cũ là trạng thái trước dọn; full replay mọi ứng viên cần tái tạo weights, không coi đây là checkpoint chính bị thiếu.

# Mở rộng bằng mô hình chuỗi thời gian

Giữ nguyên bốn mô hình chính và bản trung bình **50% RF V2 + 50% Chronos**
ở phần 07. Chỉ dùng tháng 1–6/2023, cùng 10 khu vực mỗi dịch vụ. Không push
hoặc thay mô hình sản xuất tự động.

**Kết quả:** bản RF–Chronos 50/50 vẫn đứng đầu theo tiêu chí May đã thống
nhất. Bản mới được chọn là `TFT_residual48_cov45_long`, June seed42 đạt
MAE **20.088203 / 1.771626** (Yellow/Green), so với đối chứng
**19.228467 / 1.703480**. Chưa có bản mới vượt đối chứng trên cả hai dịch vụ.
Xem [báo cáo tổng hợp cuối](Tong_hop_cuoi_20261222/BAO_CAO_TONG_HOP.md).

## Ba lượt thử

1. `run_temporal.py`: 9 cấu hình DeepAR–NB, TSMixer và TFT compact, so sánh
   trực tiếp với học hiệu chỉnh quanh mức nhu cầu lịch sử theo tuần. Cùng
   tám biến số/chu kỳ thời gian và mã vùng; không đưa ma trận 45 đặc trưng
   RF vào các mạng của lượt đầu. Thử thêm độ dài cửa sổ.
2. `run_revision.py`: 8 cấu hình, thay tham số hóa độ phân tán NB theo quy
   mô vùng, thêm ablation cov45 cho TSMixer/TFT, tách riêng bản `long` tăng
   ngân sách huấn luyện gấp ba. Không dùng dự đoán của RF làm đầu vào mạng.
3. `run_normalization.py`: 4 ablation về BatchNorm theo từng vị trí
   thời gian/vùng và temporal block gần mã tham chiếu. Tách riêng thay đổi
   normalization khỏi thay đổi temporal block; thêm một bản huấn luyện dài.
   Đây vẫn là triển khai PyTorch riêng, không chạy mã TensorFlow chính thức.

Tất cả là **bản nhỏ tự triển khai bằng PyTorch theo kiến trúc công bố**,
không phải GluonTS, TFT chính thức hoặc tái lập đầy đủ bài báo. Không có
trọng số pretrained. Các package chính thức chưa có trong môi trường;
tải bằng Python lỗi DNS, và không có MCP Playwright để thực hiện tải qua
trình duyệt theo yêu cầu trước đó của người dùng.

## Cấu trúc phương pháp

- DeepAR: LSTM học chung các vùng, teacher forcing, negative-binomial
  likelihood trên số đếm, trung vị làm dự báo điểm. Bản residual dùng mức
  nền dương nhân hệ số dự báo; không áp phân phối NB lên phần dư có thể âm.
- TSMixer: hai block MLP trộn theo thời gian và giữa mười vùng; mô hình
  học từ chuỗi đầu vào và các biến đã biết của giờ dự báo.
- TFT compact: static embeddings/context GRN, variable selection, LSTM
  encoder/decoder, gated residual, enrichment, shared-value attention và
  quantile head. Horizon một giờ. Trọng số attention không phải bằng chứng
  quan hệ nhân quả; các phân vị chưa qua hiệu chuẩn.
- Mức nền theo tuần lấy từ phép biến đổi nhân quả hiện có của RF V2,
  không từ estimator RF. Các biến cov45 chỉ được thử ở cấu hình ghi rõ tên.

## Đánh giá

Train tháng 1–4. Ba fold mở rộng theo thời gian, seed42. Fit đầy đủ với
seed42 và seed73; chọn một cấu hình chung bằng trung bình MAE chuẩn hóa
trên May của hai dịch vụ và hai seed. Seed42 là kết quả chính định trước,
seed73 đo độ ổn định; không lựa seed theo June. Mô hình học riêng cho mỗi
dịch vụ, không trộn nhãn Yellow/Green.

Lượt đầu: 120 bước mỗi CV fit, 400 bước mỗi train refit. Revision `long`:
360/1200 bước. Các bản còn lại vẫn 120/400 để so sánh thay đổi ở cùng ngân
sách. Không early stopping/refit trên May. Đại diện mỗi họ khóa trên May
trước khi mở June trong từng lượt.

June đã được xem trong các vòng trước. May cũng được dùng lặp lại để
chọn mô hình, nên cần công bố hạn chế thích nghi với validation/test.
Không gọi kết quả này là tối ưu toàn cục hay kiểm định độc lập hoàn toàn.
Đối chứng Chronos có nguy cơ trùng nguồn pretraining chưa được xác minh.

## Tệp và lệnh

- `Ket_qua_20261222/`, `Ket_qua_revision_20261222/`: manifest, tham số,
  checkpoint `.pt`, trace loss, dự đoán May/June và bảng điểm từng seed.
- `Ket_qua_normalization_20261222/`: cùng loại bằng chứng cho bốn ablation
  bổ sung. Tổng ba lượt: 21 cấu hình, 126 CV fits, 84 train refits.
- `Tong_hop_20261222/`, `Tong_hop_revision_20261222/`: kiểm chứng từng lượt.
- `Tong_hop_cuoi_20261222/BAO_CAO_TONG_HOP.md`: so sánh cuối với bản trung
  bình đã giữ, bảng xếp hạng May, bảng June, chi phí và biểu đồ PNG/SVG.

Chạy từ gốc repo với môi trường hiện tại có PyTorch/sklearn/pandas/pyarrow/scipy:

```powershell
python -B -X utf8 -m unittest discover -s Mo_hinh/08_Temporal_Models -p test_temporal.py -v
python -B -X utf8 -m unittest discover -s Mo_hinh/08_Temporal_Models -p test_normalization.py -v
python -B -X utf8 Mo_hinh/08_Temporal_Models/verify_temporal.py
python -B -X utf8 Mo_hinh/08_Temporal_Models/verify_temporal.py --revision
python -B -X utf8 Mo_hinh/08_Temporal_Models/verify_temporal.py --normalization
python -B -X utf8 Mo_hinh/08_Temporal_Models/summarize_all.py
```

Hai runner huấn luyện từ chối ghi đè thư mục kết quả đã tồn tại. Khi chạy
lại thí nghiệm, dùng `rerun_experiment.py` với thư mục mới:

```powershell
python -B -X utf8 Mo_hinh/08_Temporal_Models/rerun_experiment.py --round initial --output outputs/temporal_rerun
python -B -X utf8 Mo_hinh/08_Temporal_Models/rerun_experiment.py --round revision --output outputs/temporal_revision_rerun
```

Các trình tổng hợp mặc định kiểm chứng bộ kết quả cố định ngày 20261222.
Chỉ nạp `.pt` do chính thí nghiệm tạo; checkpoint chứa đối tượng Python.

Nguồn: [DeepAR](https://arxiv.org/abs/1704.04110),
[TSMixer](https://arxiv.org/abs/2303.06053),
[TFT](https://arxiv.org/abs/1912.09363).
Mã tham chiếu cho ablation normalization/core:
[Google Research TSMixer basic](https://github.com/google-research/google-research/blob/master/tsmixer/tsmixer_basic/models/tsmixer.py).
Lượt đầu dùng LayerNorm theo kênh và temporal bottleneck; lượt normalization
kiểm tra BatchNorm theo cặp thời gian/vùng và thêm temporal block gần mã
tham chiếu. Các khác biệt này được ghi rõ để không đồng nhất bản tự triển
khai với kết quả benchmark chính thức.
