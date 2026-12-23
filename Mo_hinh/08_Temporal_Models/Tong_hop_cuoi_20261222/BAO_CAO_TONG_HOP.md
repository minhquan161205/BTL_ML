# Tổng hợp mở rộng chuỗi thời gian — 22/12/2026

**Đã hoàn thành:** 21 cấu hình mới (9 lượt đầu + 8 refinement + 4 normalization/core ablation), 126 lượt fit CV và 84 checkpoint fit train với hai seed; 112 bảng dự đoán May/June đã được nạp checkpoint và kiểm chứng. Tổng từ các vòng: 66 cấu hình thí nghiệm, thêm RF V2 làm đối chứng. Không thay bốn mô hình chính hoặc bản trung bình RF–Chronos cũ.

**Lựa chọn theo May trên toàn bộ các lượt:** `RF_plus_Chronos-3 Mini_w0.5`. Mô hình đơn đứng đầu theo May: `TabM_official_seasonal`. Ứng viên chuỗi thời gian mới đứng đầu theo May: `TFT_residual48_cov45_long`.

Bản trung bình cũ là 50% RF V2 + 50% Chronos, context 672 giờ, joint_zones. Tất cả cấu hình dùng chung cho Yellow và Green, nhưng tham số học riêng trên từng dịch vụ. Dự báo rolling một giờ, chỉ dùng lịch sử đã quan sát.

## Kết quả June: đại diện đã khóa bằng May

| Phương pháp | Yellow MAE | Yellow RMSE | Green MAE | Green RMSE |
|---|---:|---:|---:|---:|
| Random Forest V2 | 19.753303 | 29.890339 | 1.738495 | 2.700882 |
| CatBoost_seasonal_sqrt | 19.705047 | 29.924422 | 1.732737 | 2.670870 |
| TabM_official_seasonal | 19.818860 | 29.990005 | 1.741071 | 2.683993 |
| Chronos-3 Mini | 19.818569 | 29.820609 | 1.727504 | 2.686420 |
| RF_plus_Chronos-3 Mini_w0.5 | 19.228467 | 29.110660 | 1.703480 | 2.640307 |
| DeepAR_NB_direct_48 | 26.613194 | 40.717910 | 1.839028 | 2.952283 |
| TSMixer_residual_168 | 22.097849 | 33.328966 | 1.901196 | 2.970504 |
| TFT_compact_direct_48 | 24.696858 | 37.088441 | 1.946945 | 3.183548 |
| DeepAR_scaled_direct48_long | 21.387222 | 32.259930 | 1.804167 | 2.820806 |
| TSMixer_residual168_cov45 | 20.412828 | 30.834477 | 1.862090 | 2.947740 |
| TFT_residual48_cov45_long | 20.088203 | 30.425738 | 1.771626 | 2.765561 |
| TSMixer_BN_residual168_cov45 | 20.435199 | 30.764786 | 1.849900 | 2.900628 |

## Quyết định sau thử nghiệm

Ứng viên mới `TFT_residual48_cov45_long` chưa vượt bản trung bình đã giữ: MAE June cao hơn 4.471% ở Yellow và 4.000% ở Green. Lựa chọn theo May vẫn là `RF_plus_Chronos-3 Mini_w0.5`; không thay mô hình chính.
Các kiến trúc mới có thêm cách học chuỗi, tương tác vùng và dự báo phân phối, nhưng chưa có phương án mới vượt trội toàn diện về sai số và độ phức tạp trong ngân sách thử này. Các lợi ích phương pháp được báo cáo riêng; không quy đổi tên kiến trúc thành ưu thế thực nghiệm.

## Đóng góp của từng thay đổi trên May

Trung bình hai seed; số dương là giảm MAE, số âm là kém hơn. Các cặp so sánh cố định dịch vụ và cùng giao thức. Hai seed chưa đủ để khẳng định ý nghĩa thống kê.

| Thay đổi | Giảm MAE Yellow (%) | Giảm MAE Green (%) |
|---|---:|---:|
| NB dispersion scaling | 15.082 | 1.585 |
| NB training budget | 4.300 | 1.743 |
| TSMixer seasonal residual | 11.508 | -0.107 |
| TSMixer causal covariates | 5.958 | 1.937 |
| TSMixer normalization | 2.864 | 1.539 |
| TSMixer longer training | -6.133 | -6.091 |
| TFT causal covariates | 18.299 | 3.614 |
| TFT longer training | 1.813 | 0.582 |

## Cách cải tiến và ý nghĩa

| Hướng | Cách làm mới so với bốn thuật toán chính | Điều cần lưu ý |
|---|---|---|
| DeepAR–NB | Một LSTM học chung 10 vùng, mô hình hóa phân phối đếm; thử shape thông thường và shape theo quy mô vùng | Dự báo xác suất phù hợp dữ liệu đếm nhưng không tự bảo đảm MAE thấp |
| TSMixer | Học tương tác giữa vùng và thời gian bằng residual MLP | Không có sẵn quan hệ địa lý hay mạng đường; chỉ học từ chuỗi |
| TFT compact | Static context, chọn biến, LSTM, attention chung value, dự báo phân vị | Bản CPU nhỏ tự triển khai; attention không phải giải thích nhân quả |
| Seasonal residual | Cho mạng học hiệu chỉnh quanh mức nhu cầu theo giờ/ngày/vùng | Mức nền tính từ quá khứ, không dùng dự báo RF để tạo residual |
| cov45 và long | Ablation thêm thông tin lịch sử nhân quả; tách riêng ngân sách 400/1200 bước | Thêm đặc trưng và tăng số bước không được coi là phát minh kiến trúc |

Bản học từ đầu có nguồn dữ liệu huấn luyện kiểm soát được, và mạng có ít tham số; đây là lợi ích về phương pháp/triển khai, không phải bằng chứng rằng điểm tốt hơn. Xem số tham số, thời gian thực đo và dung lượng trong `new_model_costs.csv`. Thời gian có tiến trình khác chạy đồng thời; thời gian inference chưa gồm bước xây Panel/tạo mức nền, không dùng để tuyên bố tốc độ end-to-end vượt trội qua benchmark có kiểm soát.

## Quy trình và giới hạn

- Ba fold mở rộng trong tháng 1–4. Hai seed42/73 ở fit đầy đủ. Chọn cấu hình theo trung bình MAE chuẩn hóa với lag168 trên May của cả hai dịch vụ và hai seed. Seed42 là kết quả chính đã định trước, không lấy seed đẹp nhất theo June.
- Mọi cấu hình/refinement được cố định trước khi chạy lượt tương ứng. Đại diện mỗi họ khóa bằng May rồi mới mở June của lượt đó. Không refit May. Nhiều lượt dùng chung May gây thích nghi với validation; không mô tả kết quả là kiểm định độc lập hoàn toàn.
- June đã được xem nhiều lần trong lịch sử phát triển; tháng này không còn là holdout chưa nhìn thấy của cả quá trình. Không dùng June để đổi lựa chọn trong các lượt mới.
- Các bản DeepAR/TSMixer/TFT là tự triển khai, dựa trên bài báo, với mạng nhỏ, một horizon và ngân sách CPU hữu hạn. Chưa chạy các thư viện GluonTS/pytorch-forecasting chính thức do thiếu package và lỗi DNS. Không kết luận đã thử hết tiềm năng của những thuật toán đó.
- Các bản mới không pretrained. Đối chứng Chronos có Taxi/NYC TLC trong nguồn pretraining; chưa xác minh trùng chính xác dữ liệu năm 2023. Hai loại mô hình không có cùng nguồn dữ liệu huấn luyện bên ngoài.
- Không có một tiêu chí khoa học tự động quy đổi độ mới kiến trúc thành điểm số chung với MAE. Báo cáo riêng độ chính xác, độ phức tạp và khả năng giải thích; không gán trọng số chủ quan để ép một bản thành thắng toàn diện.
- Thử nghiệm hiện tại không chứng minh tối ưu toàn cục. Mô hình chưa vượt đối chứng vẫn được giữ làm bằng chứng và ablation, không xóa các kết quả không đẹp.

## Tệp kết quả

`ranking_by_May.csv`: xếp hạng lựa chọn; `test_comparison.csv`: MAE/RMSE June; `new_validation_seeds.csv`: cả hai seed của 21 cấu hình; `new_model_costs.csv`: chi phí; `new_vs_preserved_blend.csv`: chênh lệch với bản trung bình; `verification.json`: kiểm chứng; biểu đồ PNG/SVG. Checkpoint, manifest, trace loss và dự đoán ở ba thư mục Ket_qua của phần 08.

Nguồn kiến trúc: https://arxiv.org/abs/1704.04110 ; https://arxiv.org/abs/2303.06053 ; https://arxiv.org/abs/1912.09363 .
