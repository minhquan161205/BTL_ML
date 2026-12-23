# Kiểm chứng RF–Chronos 50/50

**Phạm vi:** kiểm chứng công thức, backtest, độ ổn định theo nhóm, trọng số đối chứng và ứng dụng một giờ. Không thay bản RF–Chronos cũ hay bốn mô hình chính. Toàn bộ dữ liệu đánh giá chỉ thuộc tháng 1–6/2023.

**Kết quả kiểm tra phần mềm:** đạt. Tái nạp 9 checkpoint RF của các fold, kiểm tra 18 origin Chronos mới, đối chiếu 42.700 dự đoán backtest, kiểm tra 10 bảng đồng nhất thức sai số. Luồng ứng dụng đã chạy 72 yêu cầu mới, 720 dự đoán từ lịch sử, không nhận nhãn giờ cần dự báo.

**Kết quả backtest:** bản 50/50 tốt hơn cả hai thành phần về MAE trong **6/6** trường hợp dataset–tháng của tháng 2–4. Bảng bên dưới công bố cả trường hợp không thắng. Không suy ra bảo đảm cho mọi vùng, mọi giờ hoặc dữ liệu tương lai.

## 1. Công thức đúng ở nghĩa nào?

$$\hat y_B=\tfrac12\hat y_R+\tfrac12\hat y_C.$$

Hai đầu ra phải cùng khu vực, cùng giờ, cùng đơn vị số lượt đón. Trọng số không âm và tổng bằng 1 nên kết quả nằm giữa hai dự đoán, không âm nếu hai thành phần không âm. Đây là forecast combination đã được biết, không phải phát minh một kiến trúc mới.

Đặt sai số eR = dự báo RF − thực tế, eC tương tự. Với trung bình trên cùng tập mẫu, không cần giả định sai số độc lập hoặc không chệch:

$$MSE_B=\tfrac14(MSE_R+MSE_C+2\overline{e_Re_C})=\tfrac12(MSE_R+MSE_C)-\tfrac14\overline{(\hat y_R-\hat y_C)^2}.$$

Chứng minh: thay eB = (eR+eC)/2, khai triển bình phương rồi lấy trung bình. Từ đó MSE của trung bình không lớn hơn trung bình hai MSE. Muốn tốt hơn riêng RF cần 2*mean(eR*eC) < 3*MSE_R − MSE_C. Tương quan thấp hơn 1, tự nó, chưa bảo đảm thắng thành phần tốt nhất.

$$MAE_B=\tfrac12(MAE_R+MAE_C)-\overline{\min(|e_R|,|e_C|)\,\mathbf{1}_{e_Re_C<0}}.$$

Chứng minh MAE: hai sai số cùng dấu thì trị tuyệt đối cộng tuyến tính; trái dấu thì phần bị triệt tiêu bằng trị tuyệt đối nhỏ hơn. Đây là đẳng thức kiểm tra được trên từng mẫu và trên bảng dự đoán thực.

**Phản ví dụ:** thực tế 10, RF dự báo 0, Chronos dự báo đúng 10; trung bình là 5, kém Chronos. Vì vậy không tồn tại chứng minh rằng phép lấy trung bình luôn tốt hơn cả hai mô hình trên mọi dữ liệu.

## 2. Backtest và số liệu

RF của mỗi fold được fit lại trên prefix trước tháng đánh giá, gồm toàn bộ tiền xử lý. Chronos không fine-tune, chỉ nhận 672 giờ trước origin. Lịch sử đầu tháng 1 được dùng để đủ 28 ngày cho tháng 2; không lấy quan sát của giờ cần dự báo. Tháng 3 có 743 giờ vì DST.

**Giới hạn thiết kế:** đây là backtest hồi cứu của công thức đã chọn qua các vòng trước; hyperparameter RF và context Chronos từng được lựa chọn có sử dụng May. Do đó không gọi các tháng này là holdout chưa từng ảnh hưởng đến lựa chọn mô hình. May/June được tái sử dụng từ các bảng đã kiểm chứng.

| Dataset | Tháng | RF MAE | Chronos MAE | 50/50 MAE | Giảm so RF (%) | Giảm so Chronos (%) |
|---|---:|---:|---:|---:|---:|---:|
| yellow | 2 | 17.988277 | 18.018132 | 17.510378 | 2.657 | 2.818 |
| yellow | 3 | 18.962993 | 20.427448 | 18.863276 | 0.526 | 7.657 |
| yellow | 4 | 18.419053 | 19.063231 | 18.158926 | 1.412 | 4.744 |
| yellow | 5 | 19.445121 | 19.469644 | 18.838600 | 3.119 | 3.241 |
| yellow | 6 | 19.753303 | 19.818569 | 19.228467 | 2.657 | 2.978 |
| green | 2 | 1.826992 | 1.836107 | 1.810567 | 0.899 | 1.391 |
| green | 3 | 1.794074 | 1.847122 | 1.790800 | 0.182 | 3.049 |
| green | 4 | 1.737059 | 1.756088 | 1.722083 | 0.862 | 1.936 |
| green | 5 | 1.786605 | 1.776607 | 1.756707 | 1.673 | 1.120 |
| green | 6 | 1.738495 | 1.727504 | 1.703480 | 2.014 | 1.391 |

**Cấu hình dùng chung:** tỷ lệ 50/50, Chronos 672 giờ/joint10 zones chung cho Yellow và Green. RF thành phần giữ checkpoint/hyperparameter riêng đã có của mỗi dịch vụ. Không gọi toàn bộ RF hyperparameter là giống nhau. Backtest còn fit thêm RF cấu hình Yellow trên Green làm đối chứng chung; xem `backtest_metrics.csv`, cột RF_common_parameters/ensemble_common_RF.

## 3. Vì sao có cải thiện?

Bảng sau dùng June. MSE/MAE được tính trên toàn bộ mẫu, không giả định sai số không chệch. Phần triệt tiêu là lượng MAE giảm so với trung bình MAE của hai thành phần, không phải phần trăm giảm so với RF.

| Dataset | Tương quan sai số | Tỷ lệ sai số trái dấu | MAE triệt tiêu | Bias RF | Bias Chronos | Bias 50/50 |
|---|---:|---:|---:|---:|---:|---:|
| yellow | 0.9033 | 16.89% | 0.557469 | -0.0912 | -1.9923 | -1.0417 |
| green | 0.9247 | 9.19% | 0.029519 | -0.1845 | -0.4295 | -0.3070 |

## 4. Kiểm tra mọi ngày, vùng và tuần

| Dataset | Nhóm June | Số nhóm tốt hơn cả hai | Tổng số nhóm | Nhóm kém nhất so RF (%) |
|---|---|---:|---:|
| green | day | 19 | 30 | -1.469 |
| green | hour_block | 4 | 4 | 0.319 |
| green | week_in_month | 4 | 5 | 0.823 |
| green | weekend | 2 | 2 | 1.168 |
| green | zone | 6 | 10 | -0.408 |
| yellow | day | 20 | 30 | -3.388 |
| yellow | hour_block | 3 | 4 | -0.690 |
| yellow | week_in_month | 4 | 5 | 2.126 |
| yellow | weekend | 2 | 2 | 2.072 |
| yellow | zone | 10 | 10 | 0.249 |

Số âm biểu thị kém đi. Nhóm tuần được chia ngày 1–7,8–14,15–21,22–28,29–30; nhóm cuối là tuần không đầy đủ. Không thay trọng số theo vùng/giờ để làm đẹp bảng. `grouped_metrics.csv` có toàn bộ nhóm và RMSE.

## 5. Độ bất định thống kê

Bootstrap ghép cặp theo block ngày, giữ nguyên toàn bộ 10 vùng và 24 giờ trong mỗi ngày. Dùng cùng các chỉ số ngày cho hai dịch vụ, 5.000 lần, block1/3/7 ngày đã định trước. Đây là phân tích tham dò trên tháng đã được xem; không phải chứng nhận dự báo tương lai.

| Dataset | Đối chứng | Block ngày | Giảm MAE (%) | Khoảng percentile 95% (%) |
|---|---|---:|---:|
| yellow | RF | 7 | 2.657 | [2.117; 3.349] |
| yellow | Chronos | 7 | 2.978 | [2.186; 3.693] |
| green | RF | 7 | 2.014 | [1.099; 3.294] |
| green | Chronos | 7 | 1.391 | [0.432; 2.114] |

CSV còn có khoảng98,75% kiểu Bonferroni cho bốn đối chiếu để xem độ nhạy đa so sánh. Đây là khoảng xấp xỉ, chưa hiệu chỉnh toàn bộ quá trình chọn nhiều mô hình trước đây. Khoảng bootstrap của chênh lệch MAE không phải khoảng dự báo số lượt taxi của một giờ. Không lấy trung bình phân vị Chronos với điểm RF rồi gọi là khoảng dự báo đã hiệu chuẩn của ensemble.

## 6. Trọng số học từ dữ liệu, không chọn theo June

Giữ trọng số chính 0,5. Hai đối chứng có chung một trọng số Chronos cho cả hai dịch vụ: học OOF tháng2–4 = **0.350062**; học May = **0.506975**. Cả hai được lưu trước khi script mở bảng June để chấm những biến thể này. June đã được xem từ các vòng khác, nên không gọi đây là thử nghiệm mù độc lập.

Với $d_i=C_i-R_i$, $|R_i+w d_i-y_i|=|d_i|\,|w-(y_i-R_i)/d_i|$ nếu $d_i\ne0$. Do đó trọng số tối thiểu MAE trên tập calibration là weighted median của các nghiệm $(y_i-R_i)/d_i$, với trọng số $|d_i|/(n_s MAE_{lag168,s})$, rồi chặn về [0,1]. Đây là tối ưu thực nghiệm của hàm mục tiêu đã định, không phải tối ưu trên mọi dữ liệu tương lai.

| Dataset | Tháng | Đối chứng trọng số | Trọng số Chronos | MAE | RMSE |
|---|---:|---|---:|---:|---:|
| yellow | 5 | OOF_calibrated | 0.350062 | 18.892195 | 29.380623 |
| yellow | 6 | OOF_calibrated | 0.350062 | 19.267005 | 29.189113 |
| green | 5 | OOF_calibrated | 0.350062 | 1.760374 | 2.816438 |
| green | 6 | OOF_calibrated | 0.350062 | 1.707919 | 2.647356 |
| yellow | 5 | May_calibrated | 0.506975 | 18.838875 | 29.275311 |
| yellow | 6 | May_calibrated | 0.506975 | 19.229400 | 29.110308 |
| green | 5 | May_calibrated | 0.506975 | 1.756664 | 2.806154 |
| green | 6 | May_calibrated | 0.506975 | 1.703398 | 2.640214 |

Có thêm kiểm tra chuyển trọng số: dùng dự đoán OOF tháng2 để học trọng số cho tháng3; dùng tháng2–3 cho tháng4. Xem `past_only_weight_transfer.csv`. Các đường nhạy trọng số được công bố cả khi kém; không sửa bản50/50 theo điểm June.

## 7. Khả năng áp dụng đã kiểm tra

Adapter nhận bảng lịch sử từ January1 đến đúng một giờ trước origin, tái tạo chín cột F1, nạp checkpoint RF và Chronos, dự báo 10 vùng, rồi tính trung bình. Không có cột nhãn giờ hiện tại trong đầu vào mô hình. Đây là dự báo rolling một giờ, không phải dự báo cả tháng chỉ từ ngày đầu.

Đã phát lại 24 giờ liên tục từ May1 và 12 origin June cho mỗi dịch vụ: **72 yêu cầu / 720 dự đoán mới**. So với bảng đã lưu, sai khác tuyệt đối lớn nhất = **0.00006104** lượt. Đã kiểm tra yêu cầu lặp lại, nạp lại RF, nạp lại toàn bộ Chronos, từ chối nhãn hiện tại/tương lai, RF không phụ thuộc phần tương lai và Chronos không chia sẻ dữ liệu giữa origin.

| Dataset | API warm p50 (s) | API warm p95 (s) | Max (s) |
|---|---:|---:|---:|
| yellow | 0.3563 | 0.7180 | 0.7277 |
| green | 0.2452 | 0.6182 | 0.6209 |

Nạp Chronos lần đầu trong tiến trình: 9.376s. RSS tiến trình sau chạy: 866.4MiB; đây là số đo tiến trình kiểm tra, không phải cam kết tổng RAM của máy. Không dùng GPU. Thời gian API gồm kiểm tra lịch sử, tạo đặc trưng và cả hai suy luận; chưa gồm đọc file, cold loading hoặc độ trễ mạng. Chưa kiểm tra tải nhiều người dùng đồng thời.

CLI đã được chạy thật với snapshot lịch sử và xuất `replay/cli_prediction_yellow.parquet`. Recipe lưu đường dẫn tương đối, checksum hai RF, trọng số và cấu hình Chronos. File pretrained không đưa vào Git; máy khác cần cài dependency và tải đúng weights theo hướng dẫn.

## 8. Giới hạn không thể xóa bằng cách chạy lại test

- Tài liệu Chronos công bố training cutoff2025-01-15 và có NYC TLC/Taxi trong nguồn. Chưa xác minh trùng chính xác dữ liệu2023 của nhóm. Không chứng nhận kết quả là zero-shot trên dữ liệu chắc chắn chưa học. Decontamination một benchmark công bố không tự chứng minh bộ dữ liệu tự tổng hợp này đã được loại bỏ.
- June và May đã dùng ở các vòng phát triển trước; backtest mới kiểm tra ổn định hồi cứu, không phục hồi được một holdout chưa nhìn thấy. Cần dữ liệu độc lập có nguồn/range được xác minh để kết luận khái quát mạnh hơn.
- Repo là snapshot dữ liệu lịch sử; chưa có luồng pickup theo giờ đang cập nhật. Demo/app lịch sử chạy được, nhưng vận hành thực tế cần nguồn quan sát mới liên tục. Chưa chứng minh độ chính xác trên dữ liệu hiện tại ngoài2023.
- Chưa bảo đảm thắng mọi vùng/ngày/giờ; không gọi phép trung bình là kiến trúc ML mới hoặc bảo đảm toán học về độ chính xác tương lai.

## Kết luận có giới hạn

Công thức hợp lệ, đồng nhất thức sai số được kiểm chứng, và luồng dự báo từ lịch sử chạy thật được trên CPU. Bằng chứng về cải thiện chỉ áp dụng cho các bảng và điều kiện đã công bố; tính đúng đại số/phần mềm không đồng nghĩa bảo đảm thắng mô hình thành phần ở mọi dữ liệu tương lai. Phương án chính vẫn là bản50/50 đã giữ; các trọng số học thêm là đối chứng nghiên cứu.

## Tệp bằng chứng

`verification.json`, `protocol.json`, `runtime.json`, `predictions/`, `models/`, `replay/`, `analysis/` (bảng tháng/nhóm, đồng nhất thức, trọng số, bootstrap và biểu đồ). Không fit lại mô hình khi chạy finalize.

Nguồn: https://huggingface.co/amazon/chronos-3-mini/blob/main/TRAINING_DATA.md ; https://otexts.com/fpp3/combinations.html ; Künsch1989, DOI10.1214/aos/1176347265.
