# Thử nghiệm mô hình chuỗi thời gian — 22/12/2026

**Phạm vi:** 8 cấu hình mới thuộc DeepAR, TSMixer và TFT; tất cả là bản PyTorch nhỏ tự triển khai theo bài báo, không phải thư viện chính thức hay tái lập đầy đủ kết quả bài báo. Không dùng pretrained. Bản trung bình RF–Chronos cũ được giữ nguyên từng byte.

**Quy trình:** tháng 1–4 train, ba fold thời gian; CV seed42 với 120 bước, mỗi bản fit đầy đủ 400 bước ở seed42/73; các bản `_long` dùng gấp ba số bước (360/1200). Chọn một cấu hình chung bằng trung bình MAE chuẩn hóa trên May của hai seed và hai dịch vụ. Seed42 là dự báo chính đã định trước; seed73 chỉ kiểm tra độ ổn định, không lựa seed theo test. Không refit May, không early stopping bằng May.

**Lựa chọn theo May:** `RF_plus_Chronos-3 Mini_w0.5`. Ứng viên mới đứng đầu: `TFT_residual48_cov45_long`. Điểm chuẩn hóa May của ứng viên mới: 0.691393; bản RF–Chronos: 0.666581. Thấp hơn tốt hơn.

## Kết quả June — seed42 đã định trước

| Phương pháp | Yellow MAE | Yellow RMSE | Green MAE | Green RMSE |
|---|---:|---:|---:|---:|
| Random Forest V2 | 19.753303 | 29.890339 | 1.738495 | 2.700882 |
| TabM_official_seasonal | 19.818860 | 29.990005 | 1.741071 | 2.683993 |
| CatBoost_seasonal_sqrt | 19.705047 | 29.924422 | 1.732737 | 2.670870 |
| Chronos-3 Mini | 19.818569 | 29.820609 | 1.727504 | 2.686420 |
| RF_plus_Chronos-3 Mini_w0.5 | 19.228467 | 29.110660 | 1.703480 | 2.640307 |
| DeepAR_scaled_direct48_long | 21.387222 | 32.259930 | 1.804167 | 2.820806 |
| TSMixer_residual168_cov45 | 20.412828 | 30.834477 | 1.862090 | 2.947740 |
| TFT_residual48_cov45_long | 20.088203 | 30.425738 | 1.771626 | 2.765561 |

## Giá trị của từng phương pháp

- DeepAR: chia sẻ LSTM giữa 10 vùng; teacher forcing trên train; negative-binomial likelihood cho số đếm, dự báo điểm là trung vị phân phối. Bản residual học log-tỷ lệ so với mức nền dương, không áp phân phối đếm lên phần dư âm.
- TSMixer: trộn theo chiều thời gian và giữa 10 vùng trong một mạng. Bản residual học hiệu chỉnh quanh mức thường gặp theo vùng/giờ/ngày trong tuần. Đây là một mô hình học từ dữ liệu nhóm, không phải phép trung bình hai mô hình độc lập.
- TFT compact: embedding vùng, bốn static-context GRN, chọn biến lịch sử/tương lai, LSTM encoder/decoder, gated residual, static enrichment, attention chung value giữa các head và đầu ra ba phân vị. Chỉ một bước dự báo; kiến trúc và ngân sách nhỏ hơn bản bài báo. Trọng số attention không chứng minh quan hệ nhân quả.
- Ablation giữ cùng 8 biến quan sát/chu kỳ thời gian và mã vùng; thay dự báo trực tiếp bằng mức nền theo tuần + hiệu chỉnh. Lượt đầu không đưa ma trận 45 đặc trưng RF vào mạng. Lượt normalization thêm BatchNorm theo từng vị trí thời gian/vùng, với thống kê cố định khi inference, và một temporal core gần mã tham chiếu; vẫn là bản tự triển khai. Lượt revision có các bản cov45 riêng để đo thêm tác dụng đặc trưng, và các bản long riêng để đo tác dụng ngân sách huấn luyện. DeepAR revision nhân tham số shape với mức đếm trung bình theo vùng tính trên train. TSMixer có thêm thay đổi cách chuẩn hóa chuỗi khi học residual; đây là cả một phương pháp, không phải chỉ đổi hàm loss.
- Cửa sổ dự báo chỉ chứa quá khứ. Các biến lag tại giờ cần dự báo đã có sẵn; nhãn giờ đó chỉ dùng để chấm. Các biến thời tiết tương lai thực đo không được sử dụng.

## Độ ổn định và chi phí

Xem `validation_ablations.csv` cho MAE trung bình/độ lệch giữa hai seed, thời gian fit CPU và số tham số. `test_seeds.csv` công bố cả hai seed, không chọn seed tốt nhất để báo cáo. Đây là ngân sách thử hữu hạn, không phải tối ưu hết mọi siêu tham số. Không kết luận thuật toán gốc không phù hợp chỉ từ điểm một bản nhỏ.

## Giới hạn

- June đã được xem ở các vòng trước: không phải holdout hoàn toàn chưa nhìn thấy của toàn bộ quá trình. Không dùng điểm June để đổi lựa chọn của lượt này.
- RF–Chronos là đối chứng có pretrained; danh sách nguồn Chronos có NYC TLC/Taxi, chưa xác minh trùng chính xác năm 2023. Các bản mới học từ đầu nên có nguồn dữ liệu huấn luyện dễ kiểm soát hơn, nhưng điều đó không bảo đảm điểm cao hơn.
- Hai seed chưa đủ ước lượng toàn diện độ biến thiên. Phân vị DeepAR/TFT chưa được hiệu chuẩn nên không gọi là khoảng tin cậy đã bảo đảm bao phủ.
- TFT/DeepAR ở đây dùng cấu hình CPU nhỏ và lịch tối ưu cố định. Chưa chạy được GluonTS/pytorch-forecasting chính thức vì thiếu thư viện và DNS bị chặn. Không gắn nhãn kết quả này là kết quả của mọi bản DeepAR/TFT mạnh nhất.
- Không thay bốn mô hình môn học hoặc bản trung bình đã giữ. Ensemble không được coi là một kiến trúc mới.

## Bằng chứng và nguồn

`verification.json`: nạp lại các checkpoint, tính lại toàn bộ bảng dự báo và MAE/RMSE, kiểm tra SHA-256 đối chứng và mã nguồn chính. `../test_temporal.py`: kiểm tra likelihood, chống nhãn tương lai và checkpoint.

DeepAR: https://arxiv.org/abs/1704.04110
TSMixer: https://arxiv.org/abs/2303.06053
TFT: https://arxiv.org/abs/1912.09363
