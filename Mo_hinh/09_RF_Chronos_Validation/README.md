# Kiểm chứng RF–Chronos và prototype dự báo một giờ

Giữ nguyên bản **RF V2 + Chronos-3 Mini, trọng số 50/50** của phần 07.
Không thay bốn mô hình môn học, không commit/push, chỉ đánh giá tháng1–6/2023.

Mục tiêu gồm ba việc riêng: chứng minh các đồng nhất thức của công thức,
kiểm tra lợi ích thực nghiệm và xác nhận chương trình chạy được từ lịch sử.
Không có chứng minh rằng lấy trung bình luôn tốt hơn cả hai thành phần.

## Thực nghiệm

- Backtest tháng2/3/4: clone và fit RF bằng prefix trước tháng đánh giá;
  Chronos nhận đúng 672 giờ đã quan sát trước origin, không fine-tune.
  Dùng lịch sử January1 để đủ context cho đầu February. Sáu bảng backtest
  chứa 42.700 dự đoán. March có 743 giờ do DST.
- Giữ đúng RF checkpoint/hyperparameter riêng Yellow/Green hiện có. Chỉ
  trọng số và cấu hình Chronos là chung. Fit thêm RF tham số Yellow trên
  Green làm đối chứng chung; không đổi bản đang giữ.
- Công bố MAE/RMSE/bias toàn tháng, từng ngày, cả10 vùng, nhóm giờ, ngày
  thường/cuối tuần và từng block tuần, gồm cả nhóm mô hình làm kém đi.
- Kiểm tra tương quan sai số, sai số trái dấu, đồng nhất thức MSE và MAE;
  bootstrap theo block1/3/7 ngày với 5.000 lần lấy mẫu ghép cặp.
- Giữ50/50 và thêm hai đối chứng trọng số chung: học từ OOF February–April
  hoặc từ May. Trọng số là nghiệm weighted median của hàm MAE chuẩn hóa,
  được lưu trước khi script mở June để chấm các biến thể đó.
- Phát lại từ lịch sử thực tế: 24 origin liên tục từ May1 và 12 origin
  June cho mỗi dịch vụ. Tái suy luận72 lần/720 dòng, không chỉ đọc trung
  bình từ bảng cũ; kiểm tra nạp lại model, lặp lại request và chống tương lai.

Đây là **kiểm chứng hồi cứu**. Hyperparameter RF/context Chronos từng được
chọn có sử dụng May; June đã xem ở các vòng trước. Không gọi những backtest
này là holdout hoàn toàn độc lập của toàn bộ quá trình chọn mô hình.
Nguồn pretraining Chronos có NYC TLC và cutoff2025-01-15; chưa xác minh trùng
chính xác dữ liệu2023 của nhóm. Cải thiện đo được chưa chứng nhận sạch trùng
pretraining hoặc hiệu quả với mọi dữ liệu tương lai.

## Đầu vào và luồng ứng dụng

`RFChronosForecaster.forecast(history, origin)` nhận ba cột:
`target_hour` có múi giờ, `zone_id`, `pickup_count` đã quan sát.

Snapshot hiện tại yêu cầu lịch sử liên tục January1 đến origin−1 giờ, đúng
10 vùng đã huấn luyện. RF được fit đến April30 nên origin phải từ May1.
Không nhận nhãn của origin hay tương lai; từ chối thiếu giờ/vùng, trùng khóa,
counts âm/không nguyên/NaN và timestamp thiếu múi giờ.

Adapter dựng chín cột F1 từ lịch sử, chạy checkpoint RF, chạy Chronos trên
672 giờ cuối, rồi cộng hai điểm dự báo chia đôi. RF cần prefix sau train
liên tục để tái tạo mức nền, nên không gọi pipeline RF chỉ bằng một hàng mới.
Đầu ra là dự báo điểm, không phải khoảng xác suất đã hiệu chuẩn của ensemble.

Repo hiện là snapshot lịch sử. Prototype đủ để demo/replay trên dữ liệu đó;
chưa có luồng pickup realtime và chưa kiểm tra tải nhiều người dùng đồng thời.

## Chạy demo

Phiên bản đã dùng được ghi trong `requirements_verified.txt`. Có thể cài vào
môi trường Python riêng; với CPU nên chọn bản PyTorch CPU thích hợp. Phiên
hiện tại dùng dependency bổ sung trong `outputs/modern_model_deps`.

Kiểm tra weights có sẵn:

```powershell
python -B -X utf8 Mo_hinh/09_RF_Chronos_Validation/prepare_model.py
```

Máy khác thiếu cache có thể chạy với `--download-if-missing` khi có Internet.
Lệnh tải pin revision từ `../07_Strong_Models/download_manifest.json`, chỉ
hai file cần thiết, rồi kiểm checksum. Nhánh tải mới không được chạy trong
phiên này vì cache đã có và DNS shell bị chặn. Weights ở `outputs/` không push.

Chạy CLI bằng snapshot ví dụ đã tạo khi replay, chọn output mới:

```powershell
python -B -X utf8 Mo_hinh/09_RF_Chronos_Validation/predict.py --service yellow --history Mo_hinh/09_RF_Chronos_Validation/examples/yellow_observed_until_2023_04_30.parquet --origin "2023-05-01T00:00:00-04:00" --output outputs/rf_chronos_demo.parquet
```

Đầu ra có10 vùng và các cột RF, Chronos, y_pred; không làm tròn để chấm điểm.
CLI kiểm fingerprint checkpoint bằng `recipe.json` và từ chối ghi đè output.

## Bằng chứng và kiểm tra

[BAO_CAO_KIEM_CHUNG.md](Ket_qua_20261222/BAO_CAO_KIEM_CHUNG.md) ghi kết quả,
đại số, bootstrap, số nhóm thắng/thua và latency/RAM đo thực tế.

- `Ket_qua_20261222/protocol.json`: phạm vi và tham số cố định trước backtest.
- `secondary_protocol.json`: đối chứng trọng số bổ sung, ghi rõ thời điểm và
  việc June đã từng được xem trước.
- `predictions/`, `models/`: dự đoán và chín checkpoint RF của backtest.
- `analysis/`: bảng sai số theo nhóm, công thức, trọng số, bootstrap và biểu đồ.
- `replay/`:720 dự đoán mới, timing, kiểm tra nhân quả/nạp lại, output CLI.
- `verification.json`, `runtime.json`: kiểm chứng và phiên bản môi trường.

```powershell
python -B -X utf8 -m unittest discover -s Mo_hinh/09_RF_Chronos_Validation -p test_ensemble.py -v
python -B -X utf8 -m unittest discover -s Mo_hinh/09_RF_Chronos_Validation -p test_weights.py -v
```

`run_backtest.py`, `run_replay.py`, `analyze.py` tạo bằng chứng mới và từ chối
ghi đè thư mục lượt đã chạy. `finalize.py` chỉ nạp lại/đối chiếu, không fit;
ba script đầu phải hoàn thành trước khi finalize. Giữ các thư mục kết quả
đã công bố nếu thực hiện một lượt nghiên cứu khác.

Nguồn:
[Chronos training data](https://huggingface.co/amazon/chronos-3-mini/blob/main/TRAINING_DATA.md),
[Forecast combinations](https://otexts.com/fpp3/combinations.html),
Künsch1989, DOI10.1214/aos/1176347265.
