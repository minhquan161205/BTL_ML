# Đánh giá toàn diện hệ thống dự báo taxi — 18/12/2026

> **Cập nhật RF V2 sau rà soát.** Đã có hai pipeline gốc, kết quả CV và [báo cáo test tháng 6](../../Mo_hinh/04_Random_Forest/rf_v2/Ket_qua/Test_thang_6/README.md). Yellow đạt MAE 19,7533 và RMSE 29,8903. Green đạt MAE 1,7385 và RMSE 2,7009. Kiểm tra bàn giao đã hỗ trợ RF V2 và ma trận CV Ridge. Các nhận định bên dưới mô tả thời điểm rà soát trước khi bổ sung kết quả.

> **Cập nhật sau cuộc rà soát:** người dùng đã chốt Decision Tree dùng F1 gốc (9 đặc trưng, 18 cột sau one-hot), thay bản 34 cột. Điểm DT hiện tại: Yellow validation MAE 22.616167, test MAE 22.985156; Green validation MAE 1.939493, test MAE 1.894822. Xem [báo cáo hiện hành](../../Mo_hinh/03_Decision_Tree/Ket_qua_chinh/BAO_CAO_TONG_HOP.md). Các số liệu và kiểm chứng bên dưới ghi nhận bản trước thay đổi, không dùng làm bảng điểm DT hiện tại.

## Kết luận chính

Nền tảng dữ liệu và phương pháp của hệ thống tốt, có kết quả tái lập được. Chưa thể gọi là một gói bàn giao hoàn tất: còn thiếu hồ sơ kết quả, một số lệnh bàn giao đã cũ và bảng test đầy đủ. Không cần thiết kế lại toàn bộ hệ thống hoặc tìm thêm nhiều bản cải tiến của từng thuật toán để xử lý các thiếu sót này.

Phạm vi: sáu tháng đầu năm 2023, Yellow/Green, 10 vùng riêng cho mỗi dịch vụ. Dự báo một giờ bằng lịch sử đã quan sát, train tháng 1–4, validation tháng 5, test tháng 6. Linear chỉ được ghi nhận về tình trạng tệp; không đánh giá sâu hay chấm riêng mô hình này theo yêu cầu.

## 1. Đã kiểm tra thực tế

- Đọc mã pipeline chung, Ridge CV/validation/test, Decision Tree R2, RF V1/V2 và phần ensemble để xác định vai trò.
- Đếm lại từ đủ 12 Parquet raw bằng cách độc lập với phép groupby làm sạch. Mỗi dịch vụ 263 × 4.343 = 1.142.209 ô vùng–giờ đều khớp, bao gồm cờ giờ điền 0.
- Yellow: 19.493.620 dòng raw, giữ 19.269.389 chuyến; Green: 405.180 dòng raw, giữ 403.973 chuyến.
- Tính lại đặc trưng F1 từ hourly; đối chiếu dữ liệu chia tập, CV và các cột chung F1/F2. Mỗi bộ có 27.110 train, 7.440 validation, 7.200 test; các tập đúng năm/tháng, không trùng khóa và đủ 10 vùng mỗi giờ.
- Chạy lại 43 unit test phần chung, 4 test RF và 3 test R2: 50/50 đạt. Việc này không chứng minh mọi nhánh hoặc mọi điều kiện triển khai đều đúng.
- Nạp đủ bốn checkpoint Ridge F1/F2, tính lại train/validation/test. Điểm validation khớp báo cáo; điểm test F2 khớp báo cáo. Scaler mean khớp train.
- Clone hai cấu hình Ridge F2 đã lưu, fit lại chỉ trên train tháng 1–4: dự đoán tháng 5 khớp tuyệt đối, độ lệch lớn nhất bằng 0. Không chọn lại tham số.
- Kiểm chứng gói R2: hash, checkpoint, dự đoán, nhãn/khóa, điểm và tổng hợp tháng/vùng/giờ đều đạt; giữ nguyên mô hình cuối.
- RF V2: thử giao diện panel thật của cả hai dịch vụ với 5 cây; prefix, nạp lại joblib và từ chối lịch sử thiếu đều đạt. Sau đó fit riêng hai cấu hình 240 cây đã công bố trên Jan–Apr, chấm May; cả hai khớp điểm README đến độ chính xác công bố. Không tìm lại cấu hình, không mở/chấm June bằng RF.
- Xuất 214 tệp hiện đủ điều kiện đưa vào Git sang thư mục tạm độc lập: kiểm chứng Decision Tree thành công, không dựa vào raw hoặc outputs của máy gốc. Đây chưa phải thử cài mới thư viện từ đầu.
- Đối chiếu 262 tệp mã/dữ liệu/mô hình/kết quả có trước cuộc rà soát: không tệp nào bị thay đổi. Các mô hình fit phục vụ audit chỉ ở bộ nhớ/tạm, không thay checkpoint chính.

Bằng chứng chi tiết ở outputs/review_deep_20261218/. Bảng comparison_verified.csv và các dự đoán RF tái lập nằm tại đó; đây là đầu ra kiểm tra, chưa phải bộ kết quả chính được bàn giao.

## 2. Kết quả so sánh đã kiểm chứng

### Validation tháng 5

| Mô hình | Yellow MAE | Yellow RMSE | Green MAE | Green RMSE |
|---|---:|---:|---:|---:|
| Baseline lag_168 | 30.768817 | 48.503046 | 2.436828 | 3.999227 |
| Ridge F2 + interaction | 20.625578 | 30.951435 | 1.809097 | 2.810570 |
| Decision Tree R2 | 22.896556 | 34.631319 | 1.932611 | 3.033965 |
| Random Forest V2 | 19.445121 | 30.167240 | 1.786605 | 2.872813 |

Trong ba mô hình được đánh giá sâu: RF dẫn đầu MAE ở cả hai dataset. RF tốt nhất RMSE Yellow; Ridge tốt nhất RMSE Green. Không có mô hình thắng tất cả chỉ số. Không xếp hạng chéo Yellow/Green bằng sai số tuyệt đối.

### Test tháng 6

| Mô hình | Yellow MAE | Yellow RMSE | Green MAE | Green RMSE |
|---|---:|---:|---:|---:|
| Baseline lag_168 | 34.031944 | 52.665786 | 2.489028 | 4.207714 |
| Ridge F2 + interaction | 21.306289 | 31.494187 | 1.823972 | 2.778131 |
| Decision Tree R2 | 23.201339 | 34.961764 | 1.893601 | 3.025387 |
| Random Forest V2 | Chưa chấm | Chưa chấm | Chưa chấm | Chưa chấm |

Ridge giảm MAE so baseline khoảng 37,39% Yellow / 26,72% Green; R2 giảm khoảng 31,82% / 23,92%. Chưa thể kết luận thứ hạng cuối của ba mô hình khi RF chưa chấm test. Linear không được chấm lại trong cuộc rà soát.

Tháng 5 đã tham gia phát triển/lựa chọn; test tháng 6 của DT đã từng được xem. Giữ nguyên cách chia và công khai hạn chế, không biến điểm đã xem thành kiểm chứng hoàn toàn độc lập, không dùng test để chọn thêm tham số.

## 3. Đánh giá Ridge

### Điểm tốt

- Đúng lõi Ridge: bình phương sai số cộng phạt L2; alpha chọn bằng CV, không có IRLS hoặc biến đổi nhãn trong nhánh Ridge.
- Thử F1 (9 đặc trưng) và F2 (21), mỗi bộ có base/interaction; tìm alpha coarse/fine riêng theo dịch vụ và cách biểu diễn.
- Toàn pipeline được clone trong CV; encoder/scaler/basis fit trong phần học của fold. Mô hình cuối fit Jan–Apr, không ghép May.
- F2 interaction chọn alpha=3 cho Yellow, alpha=1 cho Green. Các checkpoint hiện có tái lập được, là bằng chứng mạnh hơn việc chỉ có bảng điểm.
- F2 có 1.051 hệ số sau biến đổi, nhưng vẫn tuyến tính theo các hệ số và có phạt L2; không phải mạng sâu.

### Giới hạn và phần thiếu

- Thiếu thư mục Ket_qua chuẩn gồm CV, validation/test, dự đoán, cấu hình/biên nhận và hình. Ket_qua_tai_lap hiện chỉ có bốn pipeline. Không thể xác nhận lại toàn bộ quá trình chọn alpha từ CV gốc chỉ bằng checkpoint.
- Phụ thuộc RichLinearBasisV2 của nhánh Linear. Cần đóng gói đủ module; đây là tái sử dụng bộ biến đổi, không đồng nghĩa đổi Ridge thành Linear.
- F2 dùng thời tiết của chính giờ đích được lưu sẵn. Điểm đánh giá có điều kiện giả định nowcast/forecast đã có đầu giờ; chưa chứng minh hiệu quả triển khai khi chỉ có dự báo thời tiết thật. Không gọi là rò rỉ nhãn, nhưng không được bỏ qua giới hạn thông tin đầu vào.
- Thiếu nyc_taxi_zone_coordinates.csv và nyc_zone_weather_2023.csv. Vẫn chấm trên Parquet chuẩn bị sẵn được, nhưng chưa tái dựng toàn bộ F2 từ raw được.

Nhận định: thuật toán và chất lượng tốt, bám nhiệm vụ rõ; mức hoàn thiện hồ sơ bàn giao còn trung bình.

## 4. Đánh giá Decision Tree

### Điểm tốt

- Bản R2 chung cho cả hai dataset; một cây CART, không dùng GBDT/Random Forest hoặc mô hình tuyến tính ở lá.
- Từ F1 tạo chênh lệch/tỷ lệ/chu kỳ, one-hot vùng; tổng cộng 34 cột. Mức nền cố định 0,5 lag_1 + 0,25 lag_24 + 0,25 lag_168; cây học phần dư trên thang căn, lá co về nút cha với prior 60.
- Yellow sâu 12, 276 lá; Green sâu 10, 244 lá. Kích thước checkpoint khoảng 45 KB/40 KB, dễ nạp và dự báo từng dòng độc lập.
- Giữ hai cây gốc đối chứng và đủ dự đoán, CV/thử nghiệm, cấu hình, bảng lỗi, biểu đồ và kiểm chứng hash. Đây là gói hoàn chỉnh nhất trong ba mô hình hiện tại.
- Quy tắc chọn bản chung có lý do cân bằng: R2 kém bản lịch sử phức tạp nhất khoảng 0,23% về điểm MAE chuẩn hóa chung trên validation, đổi lại tránh bộ nhớ panel dài và dễ diễn giải hơn.

### Giới hạn và phần thiếu

- Điểm dự báo thấp hơn hai pipeline mở rộng còn lại. Điều này không chứng minh làm sai thuật toán; cách mô hình hóa và ngữ cảnh đầu vào khác nhau.
- Không gọi R2 là CART nguyên thủy: cây học target đã biến đổi, có mức nền và sửa giá trị lá. Phải trình bày riêng cây gốc và R2.
- Tháng 5 được xem nhiều trong thử nghiệm; tháng 6 đã từng được xem. Không thể khôi phục tính chưa từng xem của test bằng đổi tên hoặc chạy lại.
- Các giả định suy luận vẫn là vùng đã biết, đầu vào F1 hợp lệ, lịch sử thật của các giờ trước. Kiểm tra hợp đồng dữ liệu của pipeline chung cần được giữ khi đưa vào ứng dụng.

Nhận định: cân bằng tốt giữa kết quả, độ phức tạp và bám một cây; không cần biến thành GBDT để ngang điểm các mô hình khác.

## 5. Đánh giá Random Forest

### Điểm tốt

- V1 còn mã RandomForestRegressor; V2 vẫn dùng rừng 240 cây, bootstrap và ngẫu nhiên đặc trưng, không thay bằng boosting.
- V2 thêm mức mùa vụ theo vùng/giờ/ngày từ tối đa 112 ngày quá khứ, làm mượt và biến xu hướng. Rừng học phần dư trên thang lũy thừa.
- Kiểm thử thay đổi nhãn hiện tại/tương lai không làm đổi đặc trưng hiện tại, kiểm thử prefix và DST đều đạt. Không phát hiện rò rỉ tương lai trong phạm vi các kiểm tra đã chạy.
- Hai cấu hình cuối tái lập đúng điểm tháng 5 khi chỉ học Jan–Apr. Không còn chỉ dựa trên mô tả README để tin các con số.

### Giới hạn và phần thiếu

- Chưa có checkpoint và hồ sơ CV/dự đoán của run chính trong thư mục mô hình, chưa có đánh giá cuối tháng 6. Audit không tạo thay bộ hồ sơ CV gốc.
- Cùng 9 cột F1 nhưng nhiều ngữ cảnh hơn DT/Ridge F1 vì giữ cả lịch sử panel; không coi đây là so sánh thuần thuật toán trên cùng một hàng đặc trưng độc lập.
- Mỗi lần predict cần đủ 10 vùng và toàn bộ chuỗi liên tục ngay sau train. Muốn chấm June phải truyền chuỗi May + June rồi chỉ tính lỗi phần June; không fit trên May, không gọi riêng June.
- Chi phí cao hơn: tệp joblib audit không nén có kích thước khoảng 41,2 MB Yellow / 28,8 MB Green; Ridge F2 khoảng 15,9 KB và R2 40–45 KB. Lần fit tham khảo trên runtime hiện tại với n_jobs=1 khoảng 53/47 giây RF và 2,54/2,40 giây Ridge. Đây là số đo một lần, có thể chịu tải đồng thời, không phải benchmark chuẩn hoặc yêu cầu tài nguyên bảo đảm.

Nhận định: mạnh nhất MAE validation trong ba mô hình, vẫn bám RF, nhưng triển khai và bàn giao phức tạp nhất.

## 6. So với yêu cầu đầu vào

Nguồn đối chiếu: ảnh Screenshot 2026-11-30 102154.png; slide môn học trên máy. Đề không có tỷ trọng điểm cụ thể.

| Yêu cầu | Đánh giá |
|---|---|
| Dữ liệu tự tìm, tối thiểu 2 bộ | Đã có Yellow và Green, mô tả phạm vi 10 vùng; cùng nguồn TLC nhưng hai dịch vụ là hai bộ dữ liệu riêng |
| Tổng hợp kiến thức đã học | Có làm sạch, đặc trưng, CV/pipeline, baseline và bốn thuật toán; Ridge trong Slide2, cây/RF trong Slide6 |
| Phân tích kết quả và lỗi | DT đầy đủ tại chỗ; Ridge có nội dung báo cáo và điểm tái lập nhưng thiếu file; RF có phân tích validation, còn test và bảng tổng hợp chung |
| Điểm cộng ngoài phần dạy, mới nhất về ML | Chưa có minh chứng đủ chắc để khẳng định đạt trọn; các cải tiến hiện tại có giá trị nhưng cần nguồn và đối chiếu nội dung slide |
| Báo cáo cuối kỳ in quyển bìa mềm | Còn cần báo cáo cuối, trình bày/kiểm tra và bản in; không suy ra các DOCX cũ đã là báo cáo hoàn chỉnh |

Slide6 có Gradient Boosting ở trang PDF 54–56 và các trang tiếp sau. Vì vậy, chỉ thêm GBDT/ensemble chung chung chưa tự động chứng minh kiến thức ngoài bài giảng. Cần nêu phần đóng góp cụ thể vượt nội dung đã học và tài liệu tham khảo tương ứng; không bắt buộc một mô hình mới phải thắng mọi chỉ số. Không cần khẳng định một phương pháp là “mới nhất” nếu chưa có căn cứ.

Đề được cung cấp không bắt buộc web/app. Có thể bàn giao bằng lệnh/notebook và demo dự đoán; nếu nhóm làm giao diện thì đó là lựa chọn bổ sung.

## 7. Việc còn lại theo thứ tự ưu tiên

1. Khôi phục/đóng gói kết quả chính của Ridge và RF: CV, cấu hình chọn, checkpoint, dự đoán, điểm và hash. Nếu chạy lại phải ghi rõ run tái lập, không giả vờ là run gốc.
2. Khóa lựa chọn Linear/RF trước chấm tháng 6. Với RF chuẩn bị đầu vào May+June theo đúng lịch sử nối tiếp; đánh giá chỉ June. Giữ mọi cấu hình sau khi xem test.
3. Tạo hai lớp so sánh: bản cơ bản trên cùng F1 và pipeline mở rộng tốt nhất. Nêu rõ F2/weather và bộ nhớ lịch sử, không quy hết cải thiện cho thuật toán lõi.
4. Tổng hợp sai số theo dataset/vùng/giờ/mức nhu cầu, chất lượng so baseline, chi phí và giới hạn. Chất lượng tuyệt đối khác giữa Yellow/Green không phải thước đo mô hình bên nào tốt hơn.
5. Bổ sung nguồn/khả năng tái tạo dữ liệu thời tiết và điều kiện sẵn có khi dự báo, hoặc ghi rõ chỉ nghiệm thu ở mức dữ liệu đã chuẩn bị sẵn.
6. Đồng bộ bước 7 và README: kiểm tra grid đã được cập nhật Ridge, nhưng kiem_tra_ban_giao.py còn dùng giao diện smoke/F0/F_lag/F1 cũ nên không phù hợp entry Ridge hiện tại. Vài tài liệu vẫn ghi Git bỏ qua Ket_qua dù .gitignore nay cho phép push. Thay requirements_verified.txt bằng hướng dẫn môi trường hiện có khi chỉnh tài liệu.
7. Hoàn thiện phần điểm cộng bằng phương pháp/cơ chế ngoài slide có nguồn và thực nghiệm; hoàn thành báo cáo, slide và tập bảo vệ. Các thành viên phải giải thích được core lẫn mở rộng của mình.

## 8. Dự đoán điểm khi hoàn thành toàn bộ

Không chấm điểm hiện trạng. Các mức sau là dự đoán chủ quan, không phải rubric chính thức của thầy và không có tỷ trọng điểm tự đặt thay giảng viên.

| Kịch bản hoàn thành | Điểm kỳ vọng tham khảo /10 |
|---|---|
| Đủ bốn mô hình, test/hồ sơ/so sánh đúng, phân tích lỗi và báo cáo/bảo vệ tốt; phần mới chủ yếu là cải tiến hiện có | Khoảng 8–9 |
| Hoàn thành các phần trên và phần ngoài slide được chứng minh rõ bằng nguồn, thực nghiệm, phân tích đánh đổi; bảo vệ thuyết phục | Khoảng 9–9,5 |
| Còn thiếu minh chứng, không giải thích được đầu vào thời tiết/lịch sử, dùng test để chọn mô hình hoặc không tái lập được | Có thể thấp hơn các mức trên dù điểm dự báo đẹp |

Điểm 10 không thể dự đoán chắc từ mã nguồn hoặc MAE. Chưa có căn cứ để tự quy đổi bao nhiêu phần trăm giảm MAE thành bao nhiêu điểm. DT đứng cuối bảng không tự động làm giảm điểm nếu trình bày đúng, có đối chứng và phân tích nguyên nhân/đánh đổi có bằng chứng.

## 9. Tệp kiểm chứng và tính toàn vẹn

- outputs/review_deep_20261218/initial_snapshot.json và integrity.json: 262 file gốc không đổi.
- raw_independent_count.json: đếm lại từng ô từ 12 raw.
- shared_audit.json, data_partitions.csv: tính lại đặc trưng, hợp đồng dữ liệu, cách chia và lỗi giao diện bàn giao Ridge.
- ridge_direct_metrics.csv, ridge_models.json, ridge_fixed_reproduction.json: điểm/checkpoint/tái lập Ridge.
- rf_reproduction_protocol.json, rf_reproduction.json, rf_reproduced_*_validation.parquet: cấu hình cố định và dự đoán kiểm chứng RF, không có June RF.
- tests_*.log, tree_verify.log: kết quả 50 tests và gói cuối DT.
- fresh_export.json, fresh_export_tree.log: thử gói Git đủ điều kiện ở thư mục mới, chưa thử cài môi trường mới.
- comparison_verified.csv: bảng điểm kiểm chứng tổng hợp.

Không sửa mã thuật toán, không chấm test Linear/RF, không thay checkpoint chính và không commit/push trong lần rà soát này.
