# Ridge Regression — phương pháp và kết quả thí nghiệm

**Luồng chính: so sánh F1/F2 → chọn F2 bằng validation → phân tích bổ sung chỉ trên F2.** Phần Ridge tự quản lý mã tạo tương tác và mô hình; không cần thư mục Linear để chạy.

1. **Lựa chọn bộ đặc trưng (mục 2–7):** F1 có 9 biến gốc, F2 có 21 biến gốc. Với mỗi dịch vụ, CV tháng 1–4 chọn biểu diễn base/interaction và alpha trong từng bộ. Từ 8 cấu hình CV của hai dịch vụ, giữ 4 ứng viên validation. MAE tháng 5 chọn **F2 + interaction cho cả Yellow và Green**; đây là căn cứ chọn F2, không phải số đặc trưng nhiều hơn hay MAE CV thấp nhất.
2. **Đánh giá cuối (mục 8):** chấm hai mô hình Ridge F2 đã chọn trên test tháng 6, phân tích lỗi và vẽ năm hình chính. Bốn pipeline F1/F2 đã lưu được giữ để đối chiếu và tái lập quá trình lựa chọn.
3. **Phân tích bổ sung trên bộ đã chọn (mục 10):** chỉ dùng **F2** để đối chiếu OLS–Ridge trên cùng biểu diễn, khảo sát mở rộng tương tác và độ nhạy hệ số. Chẩn đoán phần dư dùng dự đoán test đã lưu. Không triển khai thêm F1 cho mục này, không chọn lại mô hình cuối bằng test.

## 1. Các kiến thức cần hiểu để đọc kết quả và bảo vệ

### Một mẫu và một đặc trưng là gì?

Một mẫu là một vùng ở một thời điểm dự báo theo giờ. Nhãn `pickup_count` là số lượt đón cần dự báo. Đặc trưng là thông tin đầu vào, như vùng, giờ, số lượt đón giờ trước. Yellow và Green được huấn luyện, chọn tham số và đánh giá riêng; MAE của Green nhỏ hơn không có nghĩa mô hình Green tốt hơn, vì quy mô nhu cầu khác Yellow.

`lag_1` là số lượt đón của cùng vùng cách thời điểm dự báo 1 giờ; tương tự `lag_2`, `lag_24`, `lag_168`. `rolling_mean_24` là trung bình và `rolling_std_24` là độ lệch chuẩn của 24 giờ đã qua. Độ lệch chuẩn lớn nghĩa là lịch sử dao động mạnh. Các biến lịch sử được tạo từ chuỗi đã dịch 1 giờ, không chứa nhãn của giờ đang dự báo.

### OLS, Ridge và alpha

OLS chọn các hệ số để tổng bình phương sai số dự báo nhỏ nhất. Ridge bổ sung phạt L2: hạn chế tổng bình phương của các hệ số, giúp hạn chế việc mô hình dựa quá mạnh vào một vài cột hoặc các cột tương quan cao.

Với ma trận đầu vào sau biến đổi là Z, Ridge tối thiểu hóa:

`sum((y - (b + Z @ w))^2) + alpha * sum(w^2)`

`w` là các hệ số, `b` là hệ số chặn; hệ số chặn không bị phạt trong cấu hình này. Alpha nhỏ cho phép hệ số linh hoạt hơn; alpha lớn ép hệ số về gần 0 mạnh hơn. Alpha quá lớn có thể làm mô hình bỏ lỡ quy luật. Không suy ra alpha càng lớn càng tốt hoặc alpha chọn bằng 100 nghĩa là hệ số giảm 100 lần.

Ridge ở đây dùng `fit_intercept=True`, các tham số khác theo sklearn và được lưu đầy đủ trong JSON. Đã tìm alpha bằng CV, không phải chỉ chạy alpha mặc định bằng 1.

**Phân biệt alpha và hệ số mô hình:** alpha là **siêu tham số** do quy trình thử nghiệm lựa chọn; w và b là **tham số được học** từ dữ liệu trong mỗi lần fit. Chọn alpha = 3 không có nghĩa mọi hệ số đều bằng 3. Với alpha đã cố định, Ridge tự tìm w, b để hàm mục tiêu trên nhỏ nhất. Thay tập train thì hệ số có thể thay đổi dù vẫn giữ alpha = 3.

OLS và Ridge đều thuộc hồi quy tuyến tính. Khác biệt chính là OLS không có phạt L2, còn Ridge có phạt L2 khi alpha > 0. Nếu một cấu hình trong phần Linear có dùng Ridge, cần gọi đúng cấu hình đó là hồi quy có điều chuẩn; chỉ riêng việc dùng Ridge chưa đủ để kết luận họ làm sai đề. Luồng mô hình chính kế thừa bảng kết quả Linear; mục 10 fit thêm OLS tham chiếu trên đúng biểu diễn đối chiếu để tách tác dụng L2, không chạy lại quy trình tối ưu của người 1. Tên thư mục Linear cũng không chứng minh mọi cấu hình trong đó đều là OLS thuần.

**Tại sao cần điều chuẩn?** Các biến như lag_1, lag_2 và rolling_mean_24 thường biến động cùng nhau, gọi là tương quan giữa đặc trưng. Khi nhiều cột giải thích thông tin gần giống nhau, OLS có thể cho các hệ số lớn bù trừ nhau và nhạy với dữ liệu train. Phạt L2 khuyến khích các hệ số có độ lớn vừa phải, thường giúp mô hình ổn định hơn. Ridge thường làm hệ số nhỏ lại, không chủ đích đưa chúng về đúng 0 để chọn bỏ đặc trưng.

**Overfitting và underfitting:** overfitting là học quá sát các chi tiết của train, khiến dự báo dữ liệu mới kém; underfitting là mô hình bị hạn chế quá mức nên chưa học đủ quy luật. Alpha quá nhỏ có thể chưa điều chuẩn đủ; quá lớn có thể gây underfitting. Ridge có thể có lỗi trên train lớn hơn OLS nhưng lỗi trên dữ liệu mới nhỏ hơn. Đây là khả năng cần đo bằng CV/validation, không phải bảo đảm Ridge sẽ thắng.

### One-hot và chuẩn hóa là hai việc khác nhau

One-hot chuyển biến phân loại thành các cột 0/1. Ví dụ vùng A/B/C thành ba cột, tránh để mô hình hiểu mã vùng 30 lớn gấp ba mã vùng 10. Đây là mã hóa biến phân loại.

StandardScaler chuẩn hóa các biến số bằng trung bình và độ lệch chuẩn đã học trên train, để các cột có thang đo hợp lý khi dùng phạt L2. One-hot không phải StandardScaler. Khi nói bộ F1 có 9 đặc trưng, đó là 9 đặc trưng gốc trước khi chuyển thành nhiều cột để tính toán.

### CV, fold và rò rỉ dữ liệu

CV (cross-validation) là cách thử một cấu hình trên nhiều lần chia train/phần chấm. Mỗi lần chia gọi là một fold. Dữ liệu theo thời gian nên luôn dùng quá khứ để học, tương lai để chấm:

| Fold | Phần học | Phần chấm CV | Số mẫu học | Số mẫu chấm |
|---|---|---|---:|---:|
| 1 | Tháng 1 | Tháng 2 | 5.760 | 6.720 |
| 2 | Tháng 1–2 | Tháng 3 | 12.480 | 7.430 |
| 3 | Tháng 1–3 | Tháng 4 | 19.910 | 7.200 |

Mỗi dịch vụ có 27.110 mẫu trong train tháng 1–4. Encoder và scaler chỉ học từ phần train của fold đang chạy. Nếu học các thống kê từ toàn bộ tháng 1–4 trước khi chấm tháng 2, mô hình đã dùng thông tin tương lai; đó là rò rỉ dữ liệu.

Phần chấm của fold vẫn thuộc train tháng 1–4; validation tháng 5 là tập riêng để chọn bộ đặc trưng cuối. Điểm CV được dùng chọn cấu hình nên có thể lạc quan sau khi thử nhiều cấu hình. Cả CV và tháng 5 đều tham gia lựa chọn; test tháng 6 được giữ cho đánh giá cuối độc lập.

### Alpha được chọn chính xác như thế nào?

Trong mỗi tổ hợp **dịch vụ × bộ đặc trưng × cách biểu diễn**, giữ nguyên cách chia ba fold và thử các alpha của lượt thô rồi lượt tinh (mục 3). Với mỗi alpha:

1. Tạo pipeline mới cho fold 1, học encoder/scaler/basis và hệ số Ridge chỉ từ tháng 1, dự đoán tháng 2 rồi tính MAE.
2. Tạo pipeline mới cho fold 2, học tháng 1–2, chấm tháng 3.
3. Tạo pipeline mới cho fold 3, học tháng 1–3, chấm tháng 4.
4. Tính `MAE_CV = (MAE_fold_1 + MAE_fold_2 + MAE_fold_3) / 3`.
5. Chọn alpha có MAE_CV nhỏ nhất trong các giá trị đã thử. Không chọn bằng lỗi trên phần vừa fit, không dùng tháng 5 để tìm alpha.

Ví dụ thực tế: **Yellow / F1 / interaction, alpha = 3** có MAE lần lượt **19.794994; 20.416960; 19.980535**. Trung bình là **20.064163** (tính bằng số đầy đủ trong CSV, số ở đây làm tròn 6 chữ số). Alpha = 3 được chọn vì có MAE trung bình thấp nhất trong 15 alpha đã thử cho tổ hợp này, không phải vì một fold riêng lẻ tốt nhất. Các điểm nằm trong `Ket_qua/cv.csv`, lọc `case_id = yellow_F1_interaction`; `Ket_qua/cv_folds.csv` giữ dạng mỗi fold một dòng. Cấu hình và alpha chọn nằm trong `Ket_qua/cau_hinh.json` → `cv.cases`.

Mỗi dịch vụ có bốn cấu hình CV: F1/base, F1/interaction, F2/base, F2/interaction. Trong từng bộ F1/F2, chọn biểu diễn và alpha theo MAE CV; cả bốn ứng viên được giữ hiện tại đều dùng interaction. Chấm bốn ứng viên trên validation tháng 5 rồi chọn một mô hình cuối cho Yellow, một cho Green. Alpha không được tìm lại bằng tháng 5.

Không trộn ngẫu nhiên các mẫu như K-fold thông thường vì dự báo theo thời gian: train không được chứa thời điểm tương lai so với phần chấm. Ba fold dùng cửa sổ train mở rộng dần; chúng không độc lập hoàn toàn vì phần train có chồng lặp. Tháng 4 không cần xuất hiện trong phần học của một fold CV: sau CV, nó sẽ được dùng khi refit.

### Train, CV, validation và test giữ vai trò gì?

| Dữ liệu | Vai trò trong quy trình Ridge này | Có dùng học hệ số? | Có dùng chọn alpha/bộ đặc trưng? |
|---|---|---|---|
| Tháng 1–4: train phát triển | Chứa các phần học/chấm của CV; sau khi chốt cấu hình dùng toàn bộ để refit | Có, nhưng mỗi fold chỉ dùng phần quá khứ của fold; refit mới dùng toàn bộ | Có, thông qua điểm ba fold |
| Phần chấm của fold: tháng 2, 3, 4 | Đo lỗi ngoài phần học của từng lần fit, vẫn nằm trong train phát triển | Không trong chính fold đang chấm; có thể có trong train của fold sau | Có |
| Tháng 5: validation giữ riêng | Chọn bộ đặc trưng cuối giữa hai ứng viên đã chốt bằng CV của mỗi dịch vụ; đối chiếu kết quả trước đã lưu | Không | Có: chọn bộ cuối; không chọn lại alpha |
| Tháng 6: test giữ riêng | Chấm cuối theo quy trình thống nhất của nhóm | Không ở bước chấm cuối | Không |

Tên “validation” có thể dùng chung cho phần chấm trong một fold hoặc cho tập giữ riêng. Trong tài liệu này, **CV validation/fold** nghĩa là tháng 2/3/4 theo bảng fold; **validation tháng 5** là tập riêng. Nhìn tên cột `mean_test_MAE` của sklearn cũng không được kết luận đã mở test tháng 6: chữ `test` trong kết quả GridSearchCV chỉ phần chấm của fold. Scorer sklearn lưu lỗi với dấu âm để phù hợp quy tắc chọn điểm lớn; CSV báo cáo đã đổi về MAE/RMSE dương.

Có thể dùng một tập validation để chọn alpha. Quy trình hiện tại dùng CV trong train chọn alpha/cách biểu diễn, rồi dùng validation tháng 5 chọn bộ đặc trưng cuối trong hai ứng viên đã cố định. Vì vậy, **tháng 5 đã tham gia lựa chọn mô hình**, không được coi điểm của bộ thắng trên tháng 5 là đánh giá cuối độc lập. Tháng 6 được giữ riêng đến khi chốt lựa chọn rồi mới chấm tại mục 8. Không bắt buộc phải tìm alpha lại trên tháng 5; cũng chưa mở rộng vòng tìm kiếm dựa trên các lỗi tháng 5.

### Fit, predict và refit trên toàn bộ train là gì?

- **Fit:** đưa X (đầu vào) và y (nhãn) vào để học. Pipeline học danh mục one-hot, trung bình/độ lệch chuẩn của scaler, các trạng thái của basis rồi học w, b của Ridge.
- **Predict:** dùng pipeline đã học để tính dự báo cho X mới. Dùng thống kê và hệ số đã có, không fit lại bằng dữ liệu cần chấm. Nhãn thật chỉ đưa vào hàm tính lỗi sau khi đã dự đoán.
- **Refit:** sau khi chọn cấu hình bằng CV, tạo **pipeline mới chưa học**, giữ bộ đặc trưng/cách biểu diễn/alpha đã chọn, rồi fit trên **toàn bộ 27.110 mẫu tháng 1–4** của dịch vụ tương ứng. Không lấy trung bình hệ số ba mô hình fold, không giữ mô hình fold 3 làm mô hình cuối, không ghép tháng 5 vào train.

Ví dụ: Yellow F2 + interaction được CV chọn alpha = 3. Khi refit, encoder/scaler/basis học lại từ toàn bộ tháng 1–4 và Ridge học bộ hệ số trên cùng train đó. Green F2 làm tương tự với alpha = 1. Có tổng bốn pipeline được lưu (hai bộ × hai loại taxi); mỗi pipeline chỉ học tháng 1–4. Lần thu gọn hiện tại dùng lại pipeline đã học, không refit.

Trong lượt CV, code đặt `refit=False` nên GridSearchCV chỉ trả về điểm/cấu hình, chưa tự fit pipeline cuối. Entry `train_ridge_regression.py` thực hiện bước refit riêng, lưu cả pipeline để encoder/scaler/basis và Ridge luôn đi cùng nhau. Điểm trên chính train sau refit chỉ mang tính mô tả mức khớp; không dùng nó để tuyên bố khả năng dự báo ngoài mẫu.

### MAE, RMSE và độ lệch chuẩn giữa fold

MAE là trung bình độ lớn sai số. MAE bằng 2 có nghĩa dự báo lệch trung bình 2 lượt đón trên một mẫu vùng–giờ, không phải 2%. RMSE bình phương sai số trước khi lấy trung bình và căn bậc hai, nên nhạy hơn với các lần dự báo lệch lớn.

Bảng tổng hợp lấy trung bình đều ba MAE và ba RMSE của fold, không gộp tất cả mẫu thành một tập lớn để tính lại. Cấu hình được chọn theo MAE thấp nhất; RMSE chỉ bổ sung góc nhìn, không tối ưu riêng. Độ lệch chuẩn giữa ba fold (`ddof=0`) cho biết điểm dao động giữa các tháng, không phải khoảng tin cậy hay kiểm định ý nghĩa thống kê.

Dự đoán âm được chặn về 0 trước khi chấm, không làm tròn. Mọi thí nghiệm dùng cùng scorer của nhóm.

**Hàm học và thước đo chọn mô hình khác nhau:** Ridge vẫn học bằng tổng bình phương sai số cộng phạt L2. CV dùng MAE để lựa chọn alpha vì đó là tiêu chí đánh giá đã thống nhất; không có nghĩa Ridge được chuyển sang thuật toán tối thiểu MAE. RMSE được báo thêm để nhìn những lỗi lớn. Nếu MAE tốt hơn nhưng RMSE kém hơn, cần nói rõ sự đánh đổi, không kết luận thắng mọi mặt. `mean_error = mean(dự đoán − thực tế)` cho biết xu hướng: dương là dự báo dư, âm là dự báo thiếu; các sai số có thể triệt tiêu nên mean_error gần 0 không thay thế MAE.

**Đơn vị đánh giá và thời điểm có thông tin:** mỗi dòng là một vùng–giờ, mỗi dịch vụ chấm riêng. Các lag trong tháng 5 sử dụng số lượt thực tế của các giờ đã qua tại thời điểm dự báo, bao gồm lịch sử đã quan sát trong tháng 5. Đây là đánh giá dự báo từng giờ khi lịch sử được cập nhật; không phải đứng ở ngày 30/4 rồi dự báo toàn bộ tháng 5 mà không nhận dữ liệu mới. Khi triển khai cần bảo đảm các giá trị lịch sử đó đã sẵn có; nếu phải dùng dự đoán thay cho lịch sử thật, phải đánh giá lại theo cách cuốn chiếu tương ứng.

### Tương tác giữa các đặc trưng

Tương tác cho phép tác động của một biến phụ thuộc biến khác. Ví dụ, `khu vực × lag_1` cho phép số lượt giờ trước có mức ảnh hưởng khác nhau ở từng khu vực. Nếu chỉ có hệ số vùng cộng với một hệ số lag chung, mô hình chỉ đổi mức nền theo vùng; chưa có độ dốc lag riêng.

Phép nhân dùng cột vùng sau one-hot, không nhân mã vùng nguyên. Ví dụ cột `is_zone_A * lag_1` bằng lag_1 ở vùng A và bằng 0 ở vùng khác. Thêm hệ số cho cột này giúp điều chỉnh tác động lag riêng cho vùng A.

Các tương tác tái sử dụng gồm vùng × giờ, giờ × cuối tuần, vùng × cuối tuần, vùng × giờ × cuối tuần, thứ × giờ, vùng × thứ; vùng/giờ/cuối tuần × các biến chuỗi thời gian. Bộ mở rộng còn có vùng × cao điểm, cao điểm × lag, ngày lễ/cận lễ × lag và ngày lễ × biểu diễn chu kỳ giờ, khi có cột tương ứng. Không nhân tất cả cột với nhau một cách tùy ý.

Ridge vẫn tuyến tính theo các hệ số w, dù ma trận đầu vào chứa các tích tương tác giữa đặc trưng.

### IRLS và biến đổi nhãn có dùng không?

IRLS là lặp việc giải hồi quy có trọng số rồi cập nhật trọng số theo sai số, để thay đổi cách mô hình chú trọng từng mẫu. Biến đổi nhãn như căn bậc hai thay đổi thang đo y trước khi học rồi đổi ngược khi dự đoán. Cả hai đều không dùng trong đợt Ridge này: giữ nhãn gốc, không IRLS. Bộ tạo tương tác là lớp `RidgeInteractions` nằm trong mã Ridge; không import lớp hay estimator từ phần Linear.

## 2. Hai bộ đặc trưng và hai cách biểu diễn

| Bộ | Số đặc trưng gốc | Thành phần |
|---|---:|---|
| F1 | 9 | zone_id, hour, day_of_week, is_weekend; lag_1/2/24/168; rolling_mean_24 |
| F2 | 21 | F1 + is_holiday, is_before_holiday, is_after_holiday, is_rush_hour, rolling_std_24; is_precipitation, temperature_2m, relative_humidity_2m, precipitation, snowfall, wind_speed_10m, cloud_cover |

F2 dùng thời tiết cùng giờ theo schema đã có. Khi dự báo thực tế, phải có nowcast/forecast tương ứng ở thời điểm dự báo. Điểm từ thời tiết đã lưu chưa chứng minh chất lượng của hệ thống dùng dự báo thời tiết ngoài thực tế.

| Tên trong code | Các bước | Điều đang kiểm tra |
|---|---|---|
| base | One-hot/StandardScaler → Ridge | Mốc cơ bản |
| interaction | One-hot/StandardScaler → tương tác → Ridge | Thêm tương tác có giảm lỗi không? |

Mỗi bộ đặc trưng có hai cách biểu diễn: base và interaction. Chạy riêng cho Yellow và Green: 2 bộ × 2 biểu diễn × 2 dịch vụ = **8 trường hợp**. Hai cách biểu diễn trong cùng bộ dùng cùng đặc trưng gốc; số cột sau biến đổi khác nhau.

Dùng lớp `RidgeInteractions` ngay trong `train_ridge_experiments.py`. Lớp chỉ thêm tương tác khi các cột cần thiết hiện diện: vùng × giờ, vùng × giờ × cuối tuần, giờ/vùng × cuối tuần, thứ × giờ, vùng × thứ; cao điểm × vùng/lag; ngày lễ/cận lễ × lag và chu kỳ giờ; vùng/giờ/cuối tuần × các biến lag/rolling. Tích của ba biến như vùng × giờ × cuối tuần cũng có trong bộ này, không chỉ các cặp. Không có spline, đa thức bậc cao trên biến số hay IRLS. Cách tạo và thứ tự cột giữ đúng thí nghiệm Ridge đã có, độc lập với các sửa đổi Linear sau này.

Lớp tương tác không có alpha hay tham số tìm kiếm riêng; `basis_params = {}` là cấu hình cố định. Một alpha chung (`model__alpha`) điều khiển phạt L2 của mỗi mô hình Ridge, còn mỗi cột vẫn có trọng số riêng. Không áp thêm scaler sau tương tác: các tích dùng biến số đã chuẩn hóa và cột one-hot.

## 3. Cách tìm alpha

Mỗi trường hợp có hai lượt tìm kiếm:

1. Tìm thô trên `[0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000, 10000]`.
2. Lấy alpha thắng lượt thô nhân `[0.3, 0.5, 0.75, 1, 1.5, 2, 3]`, bỏ các giá trị đã thử. Ví dụ tâm 100 thì chạy bổ sung 30, 50, 75, 150, 200, 300.
3. Chọn MAE thấp nhất trên hợp của cả hai lượt, không chỉ lượt tinh. Nếu hòa, theo thứ tự ứng viên: coarse trước, fine tăng dần.

Mỗi trường hợp thử 15 alpha khác nhau: 9 coarse và 6 fine. Bản hiện tại chạy lại đủ cả hai lượt trên scikit-learn **1.8.0** cho toàn bộ 8 cấu hình. Mỗi trường hợp tự chọn alpha, không dùng chung alpha giữa base và interaction hoặc giữa F1/F2 và hai dịch vụ.

Đây là một lượt tinh chỉnh cục bộ cố định, không phải tìm nghiệm tối ưu trên mọi alpha thực. Nếu giá trị thắng ở mép vùng fine, vẫn có thể còn giá trị tốt hơn giữa các điểm chưa thử. Điểm cải thiện alpha trong bảng là chênh lệch MAE thực đo giữa coarse tốt nhất và kết quả cuối của chính trường hợp đó.

Các kết quả base trước tinh chỉnh được giữ nguyên:

| Dịch vụ | Bộ | Alpha coarse | MAE CV coarse | RMSE CV coarse |
|---|---|---:|---:|---:|
| Yellow | F1 | 10 | 23.413847 | 34.021563 |
| Yellow | F2 | 100 | 23.416976 | 34.084697 |
| Green | F1 | 100 | 2.080031 | 3.208610 |
| Green | F2 | 100 | 2.086793 | 3.214820 |

F1 là mốc cơ bản; F2 bổ sung đồng thời lịch, độ biến động và thời tiết. Đối chiếu này đánh giá hiệu quả mở rộng tổng thể, không tách riêng đóng góp của lịch và thời tiết.


## 4. Kết quả sau tinh chỉnh alpha

Bản scikit-learn **1.8.0** chạy lại **8 cấu hình, 120 alpha ứng viên và 360 điểm alpha–fold**. `cau_hinh.json` ghi phiên bản ở `scikit_learn_version`, thời điểm/run_id và cấu hình của lượt chạy hiện tại. Cách chọn chỉ dùng train/CV và validation; test không tham gia chọn lại cấu hình.

Mỗi dòng đã tự chọn alpha. Giảm MAE so với base dùng base **đã tinh chỉnh, cùng bộ đặc trưng và dịch vụ** làm mốc.

### Yellow

| Bộ | Biểu diễn | Alpha | MAE CV ↓ | ĐLC MAE | RMSE CV ↓ | Giảm MAE so với base |
|---|---|---:|---:|---:|---:|---:|
| F1 | base | 30 | 23.391339 | 0.694030 | 34.020669 | 0.0000% |
| F1 | interaction | 3 | 20.064163 | 0.260712 | 29.330853 | 14.2240% |
| F2 | base | 50 | 23.388491 | 0.598700 | 34.046895 | 0.0000% |
| F2 | interaction | 3 | 20.288559 | 0.150387 | 29.530981 | 13.2541% |

### Green

| Bộ | Biểu diễn | Alpha | MAE CV ↓ | ĐLC MAE | RMSE CV ↓ | Giảm MAE so với base |
|---|---|---:|---:|---:|---:|---:|
| F1 | base | 150 | 2.079332 | 0.060174 | 3.210075 | 0.0000% |
| F1 | interaction | 2 | 1.888549 | 0.067578 | 2.863627 | 9.1752% |
| F2 | base | 100 | 2.086793 | 0.079667 | 3.214820 | 0.0000% |
| F2 | interaction | 1 | 1.890198 | 0.089635 | 2.858096 | 9.4209% |

### Điểm từng fold tại alpha chọn

| Dịch vụ | Bộ / biểu diễn | MAE fold 1 | MAE fold 2 | MAE fold 3 | RMSE fold 1 | RMSE fold 2 | RMSE fold 3 |
|---|---|---:|---:|---:|---:|---:|---:|
| Yellow | F1 / base | 22.704857 | 24.342094 | 23.127067 | 33.228016 | 35.375316 | 33.458675 |
| Green | F1 / base | 2.144687 | 2.093855 | 1.999455 | 3.298810 | 3.269860 | 3.061556 |
| Yellow | F1 / interaction | 19.794994 | 20.416960 | 19.980535 | 28.893912 | 29.865589 | 29.233059 |
| Green | F1 / interaction | 1.975302 | 1.879894 | 1.810450 | 2.998568 | 2.829915 | 2.762398 |
| Yellow | F2 / base | 22.791475 | 24.206942 | 23.167057 | 33.265534 | 35.238404 | 33.636746 |
| Green | F2 / base | 2.181378 | 2.092514 | 1.986487 | 3.330770 | 3.257966 | 3.055723 |
| Yellow | F2 / interaction | 20.308178 | 20.462151 | 20.095350 | 29.368873 | 29.886331 | 29.337740 |
| Green | F2 / interaction | 2.012369 | 1.858395 | 1.799831 | 3.033245 | 2.783829 | 2.757215 |

### Alpha được cải thiện bao nhiêu?

Giảm MAE là chênh lệch giữa coarse tốt nhất và kết quả cuối của chính cấu hình đó. Dương nghĩa là lượt fine tìm được điểm tốt hơn; bằng 0 nghĩa là giữ nghiệm coarse.

| Dịch vụ | Bộ / biểu diễn | Alpha coarse → cuối | MAE coarse → cuối | Giảm MAE tuyệt đối | Giảm MAE tương đối |
|---|---|---:|---:|---:|---:|
| Yellow | F1 / base | 10 → 30 | 23.413847 → 23.391339 | 0.022508 | 0.0961% |
| Green | F1 / base | 100 → 150 | 2.080031 → 2.079332 | 0.000699 | 0.0336% |
| Yellow | F1 / interaction | 1 → 3 | 20.111951 → 20.064163 | 0.047788 | 0.2376% |
| Green | F1 / interaction | 1 → 2 | 1.889335 → 1.888549 | 0.000786 | 0.0416% |
| Yellow | F2 / base | 100 → 50 | 23.416976 → 23.388491 | 0.028485 | 0.1216% |
| Green | F2 / base | 100 → 100 | 2.086793 → 2.086793 | 0.000000 | 0.0000% |
| Yellow | F2 / interaction | 1 → 3 | 20.352360 → 20.288559 | 0.063801 | 0.3135% |
| Green | F2 / interaction | 1 → 1 | 1.890198 → 1.890198 | 0.000000 | 0.0000% |

### Số cột sau biến đổi

Đếm bằng các phép biến đổi chỉ fit trên train fold 1. Yellow/Green có cùng số cột trong từng tổ hợp, dù danh sách vùng riêng. 9/21 vẫn chỉ số đặc trưng gốc.

| Bộ | Gốc | One-hot/scale | Tương tác |
|---|---:|---:|---:|
| F1 | 9 | 48 | 975 |
| F2 | 21 | 65 | 1051 |

## 5. Diễn giải kết quả và giới hạn

- **Yellow:** thấp nhất trong ma trận là **F1 / interaction**, alpha **3**, MAE **20.064163**, RMSE **29.330853**; giảm MAE **14.2240%** so với F1/base đã tinh chỉnh.
- **Green:** MAE CV thấp nhất trong phạm vi F1/F2 là **F1 / interaction**, alpha **2**, MAE **1.888549**, RMSE **2.863627**; giảm MAE **9.1752%** so F1/base. Lựa chọn cuối vẫn dựa trên validation, không chỉ điểm CV.

Đối chiếu từng bước trên cùng bộ đặc trưng sau khi tự chọn alpha:

| Dịch vụ | Bộ | Giảm MAE: thêm tương tác so với base |
|---|---|---:|
| Yellow | F1 | 14.2240% |
| Yellow | F2 | 13.2541% |
| Green | F1 | 9.1752% |
| Green | F2 | 9.4209% |

Kết quả chỉ áp dụng cho cách tạo tương tác đã thử. Phần Ridge không dùng IRLS hoặc biến đổi nhãn; chưa có bằng chứng rằng thêm mọi tương tác đều cải thiện kết quả.

Mức cải thiện do cách biểu diễn và do tinh chỉnh alpha phải đọc ở hai bảng riêng. Không gán toàn bộ lợi ích của tương tác cho L2 vì đầu vào cũng thay đổi. Không so alpha giữa các cách biểu diễn theo tỷ lệ đơn giản: số cột và thang đo của ma trận khác nhau.

Các bảng ở mục 3–5 là điểm CV dùng để chọn cấu hình, không phải điểm tháng 5 hay tháng 6. Ba fold không tự chứng minh ý nghĩa thống kê. Không so trực tiếp MAE CV này với MAE validation tháng 5 của Linear/OLS. Lượt refit/chấm tháng 5 tiếp theo được trình bày riêng ở mục 7; kết quả phần trước được kế thừa, không huấn luyện lại.

Lượt fine chỉ khảo sát quanh nghiệm coarse một lần. Một số nghiệm có thể nằm ở mép vùng fine dù vẫn trong dải alpha tổng thể; có thể còn giá trị tốt hơn chưa thử. Không gọi đây là alpha tối ưu tuyệt đối.

Sau CV đã refit trên train tháng 1–4 và đánh giá tháng 5 (mục 7). Biểu đồ và phân tích lỗi theo vùng/giờ/mức nhu cầu của test tháng 6 nằm tại mục 8.

## 6. Các file và cách đọc code

Giữ năm file Python, gồm bốn file chính và một file phân tích bổ sung; không thêm thư mục kết quả:

| File | Công việc | Phần nên đọc trước |
|---|---|---|
| `train_ridge_experiments.py` | Tự tạo tương tác/pipeline, tìm alpha bằng CV trên train tháng 1–4 | `RidgeInteractions`, `GROUPS`, `make_experiment_pipeline`, `search_alphas`, `run_case`, `run_matrix` |
| `train_ridge_regression.py` | Chọn ứng viên của từng bộ, fit trên toàn bộ train, chấm tháng 5 và chọn mô hình cuối | `select_candidates`, `fit_candidate`, `select_validation_winners`, `run_validation_comparison` |
| `evaluate_ridge.py` | Nạp hai mô hình cuối, chấm tháng 6, tổng hợp lỗi; không fit | `predict_case`, `summarize_errors`, `evaluate` |
| `plot_ridge.py` | Quản lý cả tám hình: năm kết quả chính và ba chẩn đoán bổ sung | `draw`, `draw_diagnostics`, `render` |
| `analyze_ridge.py` | Đối chiếu OLS–Ridge trên cùng F2/base hoặc tương tác chung; độ nhạy hệ số và phần dư test cũ | `LinearInteractions`, `search_representation`, `coefficient_sensitivity`, `residual_diagnostics`, `run_analysis` |

Nên đọc lần lượt `run_case` → `fit_candidate` → `predict_case`, rồi `run_analysis`. Các hàm đọc dữ liệu (`load_data`), tính chỉ số (`metrics`), tạo alpha tinh chỉnh (`refined_alphas`) và lưu bảng (`write_tables`) dùng chung trong file CV; `metrics` gọi trực tiếp bộ chấm chung. `load_results` chỉ đọc cấu hình đã lưu và kiểm tra bước đã hoàn tất; các lớp kiểm chứng hash đã được bỏ để code tập trung vào phương pháp. F1 dùng loader/preprocessing chung bản đầu; F2 dùng bản v2. Cả hai dùng chung cách chia fold và scorer của nhóm. Tương tác chính nằm trong `RidgeInteractions`; tương tác đối chiếu nằm trong `LinearInteractions` ở script phân tích bổ sung. Luồng CV, validation, test, vẽ hình và cả việc nạp joblib không đọc hay import thư mục `01_Linear_Regression`. Chỉ dùng chung phần chuẩn bị dữ liệu, tiền xử lý và đánh giá trong `Chuan_bi_chung`. Đối số `family='linear'` trong factory chung chỉ chọn cách tiền xử lý cho họ mô hình tuyến tính (one-hot/StandardScaler); không phải gọi mô hình hay thư mục của người 1.

Phần lưu kết quả chỉ cần hiểu hai hàm: `write_tables` ghi các DataFrame thành CSV; `write_json` lưu cấu hình, điểm và lựa chọn mô hình. Các bước CV, validation và test giữ trạng thái `running` đến khi lưu xong mới chuyển sang `completed`. Đọc kết quả cũ chỉ dùng các file đã lưu, không cần mở lại dữ liệu train để kiểm tra hash.

`ridge_experiments.json` là cấu hình đầu vào, còn `Ket_qua/cau_hinh.json` ghi cấu hình và nguồn của kết quả thực tế đã chạy. `GROUPS = ['F1', 'F2']` là danh sách bộ được hỗ trợ; CLI và hàm tạo pipeline từ chối bộ ngoài danh sách.

Chạy từ thư mục gốc BTL_ML; khi đã có kết quả, các lệnh sau chỉ đọc và dùng lại:

```powershell
python Mo_hinh/02_Ridge_Regression/train_ridge_regression.py --service both
python Mo_hinh/02_Ridge_Regression/evaluate_ridge.py
python Mo_hinh/02_Ridge_Regression/plot_ridge.py
python Mo_hinh/02_Ridge_Regression/analyze_ridge.py
```

Chỉ khi muốn chạy một thí nghiệm mới, chọn thư mục đích chưa tồn tại:

```powershell
python Mo_hinh/02_Ridge_Regression/train_ridge_experiments.py --matrix --service both --output <thu_muc_moi>
python Mo_hinh/02_Ridge_Regression/train_ridge_regression.py --service both --results <thu_muc_moi>
```

Có thể thay `--matrix` bằng `--feature-group F2 --representation interaction`. `--smoke` dùng thư mục tạm tự dọn và chỉ đọc train. `plot_ridge.py --refresh` vẽ lại năm hình chính; mặc định giữ nguyên khi đã có đủ năm PNG, không fit lại mô hình.

| Kết quả | Nội dung |
|---|---|
| `cv.csv` | 120 dòng alpha thuộc 8 cấu hình |
| `cv_folds.csv` | 360 điểm alpha–fold, kèm thời gian/số mẫu |
| `validation.csv` | Bốn ứng viên tháng 5 |
| `test.csv`, `loi.csv` | Điểm test và lỗi theo nhóm |
| `cau_hinh.json` | Phiên bản scikit-learn, cấu hình, run_id, điểm và lựa chọn mô hình |
| `mo_hinh/` | Bốn pipeline: Yellow/Green × F1/F2 |
| `du_doan/` | Bốn bảng validation và hai bảng test |
| `chan_doan.json` | Phiên bản scikit-learn, điểm train/CV/May, hệ số và độ nhạy, thống kê phần dư và cấu hình |
| `Bieu_do/` | Năm PNG chính (01–05) và ba PNG bổ sung (06–08) |

Tổng **25 file kết quả**: 21 file chính và 4 file bổ sung; không giữ ZIP, bản sao mã hoặc thư mục run lịch sử. Bàn giao cần commit cả code và `Ket_qua/` để các file mô hình, dự đoán và báo cáo đi cùng nhau.

## 7. Validation tháng 5 và lựa chọn cuối

Từ 8 cấu hình CV, giữ cách biểu diễn tốt nhất trong từng bộ F1/F2 của mỗi loại taxi: còn bốn ứng viên, đều là interaction. Mỗi ứng viên đã được refit trên 27.110 mẫu train tháng 1–4, chấm 7.440 mẫu tháng 5. Chọn MAE validation thấp nhất cho từng loại taxi; nếu hòa thì xét RMSE. Không tìm alpha bằng tháng 5, không học hệ số từ tháng 5.

| Dịch vụ | Bộ | Alpha | MAE train | MAE CV | MAE validation | RMSE validation |
|---|---|---:|---:|---:|---:|---:|
| Yellow | F1 | 3 | 18.664270 | 20.064163 | 20.911148 | 31.459897 |
| Green | F1 | 2 | 1.760729 | 1.888549 | 1.854852 | 2.896479 |
| Yellow | F2 | 3 | 18.588827 | 20.288559 | 20.625578 | 30.951435 |
| Green | F2 | 1 | 1.743372 | 1.890198 | 1.809097 | 2.810570 |

Chọn **F2 + interaction** cho cả hai: Yellow alpha **3**, Green alpha **1**. So F1, MAE validation giảm **1,3656% Yellow / 2,4668% Green**. Đây là hai mô hình cuối, không phải hai thuật toán khác nhau.

**Kết thúc bước chọn F1/F2 tại đây.** F1 có MAE CV thấp hơn F2 ở các ứng viên interaction, nhưng quy tắc chọn bộ cuối dựa trên validation tháng 5; F2 thắng trên tập này ở cả hai dịch vụ. Vì vậy, mục 10 chỉ phân tích sâu trên F2 đã chọn. Không cần làm thêm một phiên bản F1 hoặc lặp lại phép chọn bộ trong phần bổ sung. Kết luận này áp dụng cho thí nghiệm hiện tại, không có nghĩa F2 luôn tốt hơn F1 trên mọi dữ liệu.

### Đối chiếu với bảng Linear đã lưu

Bảng dưới cập nhật từ CSV tổng hợp mới của phần Linear sau khi nhóm pull code. Đây là tham chiếu tĩnh được lưu trong báo cáo/metadata; Ridge không cần CSV hay mã Linear để chạy. Không huấn luyện lại OLS và chưa đối chiếu từng dự đoán gốc, nên đây chưa phải kiểm chứng đầy đủ về cùng điều kiện thí nghiệm.

| Dịch vụ | Mô hình | MAE tháng 5 | RMSE tháng 5 |
|---|---|---:|---:|
| Yellow | V1 OLS gốc (bảng nguồn) | 24.787665 | 36.399512 |
| Yellow | V1 AdaptiveLinear (bảng nguồn) | 20.560111 | 31.891292 |
| Yellow | V2 Tối ưu (bảng nguồn) | 20.134757 | 31.209894 |
| Yellow | Ridge F2 được chọn | 20.625578 | 30.951435 |
| Green | V1 OLS gốc (bảng nguồn) | 2.058773 | 3.193721 |
| Green | V1 AdaptiveLinear (bảng nguồn) | 1.820691 | 2.920678 |
| Green | V2 Tối ưu (bảng nguồn) | 1.780125 | 2.787842 |
| Green | Ridge F2 được chọn | 1.809097 | 2.810570 |

Theo bảng nguồn mới, MAE Ridge thấp hơn OLS gốc **16.7910% / 12.1275%** (Yellow / Green), nhưng cao hơn Linear v2 **2.4377% / 1.6275%**. So AdaptiveLinear, Yellow cao hơn **0.3184%**, Green thấp hơn **0.6368%**. Cả hai có RMSE thấp hơn AdaptiveLinear nhưng chưa thấp hơn v2. Không quy toàn bộ cải thiện so OLS cho L2 vì đầu vào/biểu diễn cũng thay đổi. Việc chọn theo tháng 5 không bảo đảm cấu hình này sẽ tiếp tục thắng trên test tháng 6.

## 8. Chấm test tháng 6, phân tích lỗi và biểu đồ báo cáo

### 8.1. Phương pháp thực hiện và những quyết định giữ cố định

Lượt chấm `test_8aff10a74ffe` dùng đúng hai pipeline đã được tháng 5 chọn: **Yellow F2 + interaction, alpha = 3** và **Green F2 + interaction, alpha = 1**. Cả hai đã học trên **27.110 mẫu tháng 1–4** mỗi dịch vụ. Chỉ gọi `predict`, không fit lại, không ghép tháng 5 vào train, không chạy CV hay đổi đặc trưng/alpha theo test. Encoder, scaler, basis và hệ số Ridge đều giữ trạng thái trong pipeline đã lưu.

Mỗi dịch vụ chấm **7.200 mẫu = 720 giờ × 10 vùng**, từ **01/06/2023 00:00 đến 30/06/2023 23:00 America/New_York**. Danh sách vùng phải khớp train; khóa vùng–giờ, thứ tự và nhãn giữa v1/v2 được đối chiếu trước khi tính điểm. Không bỏ các giờ nhu cầu thấp, nhãn bằng 0 hoặc mẫu lỗi lớn.

Baseline là **lag_168**, tức lấy nhu cầu cùng vùng, cùng giờ của tuần trước làm dự báo. Đây là baseline đã được phần chung chọn bằng tháng 5; runner kiểm tra baseline lag_168 đã được chọn bằng validation trước khi chấm test. Không thử nhiều baseline rồi chọn theo tháng 6. Ridge và baseline được chấm trên **cùng 7.200 khóa/nhãn** của từng dịch vụ, cùng quy tắc chặn dự đoán âm về 0 và không làm tròn.

Quy trình dự báo theo từng giờ, cập nhật lịch sử thật của các giờ đã qua: lag/rolling trong June có thể dùng các quan sát June đã xảy ra trước giờ đích. Vì vậy, kết quả mô tả dự báo từng giờ khi lịch sử sẵn có, không phải dự báo cả tháng tại ngày 31/5. F2 còn dùng thời tiết cùng giờ đã lưu; muốn áp dụng thực tế cần nguồn thời tiết hợp lệ tại thời điểm dự báo.

Trước khi dự báo, `cau_hinh.json` → `test` ghi cố định lựa chọn từ tháng 5, quy trình chấm và trạng thái. Runner nạp mô hình đã học, không fit lại hoặc dùng test chọn alpha. JSON hiện tại không giữ hash/biên nhận của phiên bản cũ. Trạng thái lần chấm đọc ở `test.status=completed`.

### 8.2. Kết quả test cuối

Đơn vị MAE, RMSE và mean_error là **lượt đón trên một mẫu vùng–giờ**. Số dưới đây làm tròn sáu chữ số; file [test.csv](Ket_qua/test.csv) giữ độ chính xác đầy đủ.

| Dịch vụ | Mô hình | Số mẫu | MAE | RMSE | Mean error (dự đoán − thực tế) |
|---|---|---:|---:|---:|---:|
| Yellow | Ridge F2, interaction, alpha3 | 7.200 | **21.306289** | **31.494187** | −0.295374 |
| Yellow | Baseline lag_168 | 7.200 | 34.031944 | 52.665786 | −1.032778 |
| Green | Ridge F2, interaction, alpha1 | 7.200 | **1.823972** | **2.778131** | +0.086265 |
| Green | Baseline lag_168 | 7.200 | 2.489028 | 4.207714 | +0.032917 |

Mức giảm lỗi = `100 × (lỗi baseline − lỗi Ridge) / lỗi baseline`:

| Dịch vụ | Giảm MAE so baseline | Giảm RMSE so baseline |
|---|---:|---:|
| Yellow | **37.3933%** | **40.1999%** |
| Green | **26.7195%** | **33.9753%** |

Ví dụ Yellow: MAE 21.306289 nghĩa là trung bình mỗi vùng–giờ lệch khoảng **21,31 lượt**, so với baseline lệch **34,03 lượt**. Tỷ lệ 37,39% là mức giảm của MAE so baseline, không phải độ chính xác 37,39% hay sai số dự báo 37,39%. RMSE cao hơn MAE cho thấy vẫn có những lần lệch lớn.

Mean error của Yellow hơi âm, Green hơi dương. Mean error nhỏ không có nghĩa mọi mẫu đều gần đúng: dự báo thừa và thiếu có thể bù nhau. Riêng Green, baseline có độ lệch trung bình gần 0 hơn Ridge nhưng MAE/RMSE lớn hơn; do đó không dùng riêng mean_error để xếp hạng chất lượng.

### 8.3. Liên hệ với CV, validation và phần Linear

| Dịch vụ | Cấu hình cuối | MAE CV | MAE tháng 5 | MAE tháng 6 | RMSE tháng 5 | RMSE tháng 6 |
|---|---|---:|---:|---:|---:|---:|
| Yellow | F2 / interaction / alpha3 | 20.288559 | 20.625578 | 21.306289 | 30.951435 | 31.494187 |
| Green | F2 / interaction / alpha1 | 1.890198 | 1.809097 | 1.823972 | 2.810570 | 2.778131 |

CV là trung bình ba fold, tháng 5 và tháng 6 là hai tập khác nhau. So tháng 5, MAE June tăng khoảng **3,30% Yellow / 0,82% Green**; RMSE tăng khoảng **1,75% Yellow**, giảm khoảng **1,15% Green**. Điểm June không tăng đột biến so May trong phép đo này, nhưng một tháng test chưa đủ chứng minh mô hình luôn ổn định hoặc chắc chắn không overfit.

**Không so Ridge June với Linear May.** Bảng Linear ở mục 7 là tháng 5; README phần Linear cũng ghi chưa đánh giá June, và workspace không có pipeline/dự đoán test gốc tương ứng để kiểm chứng. Vì vậy, chỉ kết luận Ridge tốt hơn **lag_168 trên June**, còn so Linear tiếp tục dùng bảng May có giới hạn truy vết đã nêu. Không huấn luyện lại phần của thành viên trước. Hiện chưa có cơ sở nói Ridge đã vượt Linear v2 trên test hay L2 là nguyên nhân duy nhất tạo ra cải thiện.

### 8.4. Các khái niệm cần hiểu khi phân tích lỗi

- **Sai số có dấu:** `error = y_pred − y_true`. Âm là dự báo thiếu, dương là dự báo dư. **Sai số tuyệt đối:** `absolute_error = abs(error)`, luôn không âm.
- **Trung vị sai số tuyệt đối:** mốc chia khoảng nửa mẫu ở mỗi phía. **P95 sai số tuyệt đối:** phân vị 95%; khoảng 95% mẫu có độ lớn sai số không vượt mốc này. Đây không phải khoảng dự báo có độ tin cậy 95% cho mẫu mới.
- **Phân tích theo nhóm:** tách mẫu theo giờ, vùng hoặc mức nhu cầu rồi tính cùng công thức MAE/RMSE trong nhóm. Mỗi mẫu xuất hiện một lần trong từng cách chia; không cộng số mẫu của cả ba cách chia với nhau.
- **Q50 và Q90 nhu cầu train:** phân vị 50% và 90% của nhãn tháng 1–4, dùng làm ngưỡng cố định cho June. Chia nhóm June bằng nhu cầu thực chỉ phục vụ phân tích sau đánh giá; không đưa nhãn June vào mô hình dự báo.
- **Tổng hợp theo ngày:** cộng 24 giờ × 10 vùng thành một điểm mỗi ngày. Nó giúp nhìn xu hướng, nhưng sai số thừa/thiếu có thể triệt tiêu; đường tổng ngày gần nhau không thay thế điểm vùng–giờ trong bảng test.

Khi kiểm tra lại MAE tổng từ các nhóm, phải tính `sum(n_nhom × MAE_nhom) / 7200`, vì nhóm nhu cầu có số mẫu khác nhau. RMSE tổng phải lấy căn của `sum(n_nhom × RMSE_nhom^2) / 7200`, không lấy trung bình các RMSE. Các nhóm giờ đều có 300 mẫu; nhóm vùng đều có 720 mẫu. Bảng đầy đủ của cả ba cách chia nằm trong [loi.csv](Ket_qua/loi.csv).

### 8.5. Phân bố và những nhóm lỗi lớn

| Dịch vụ | Trung vị lỗi tuyệt đối | P95 lỗi tuyệt đối | Lỗi tuyệt đối lớn nhất | Dự đoán thô âm đã chặn | Nhãn thực bằng 0 |
|---|---:|---:|---:|---:|---:|
| Yellow | 13.750149 | 65.848833 | 217.745304 | 82 / 7.200 | 48 / 7.200 (0,667%) |
| Green | 1.139376 | 5.719424 | 25.535342 | 839 / 7.200 | 1.476 / 7.200 (20,5%) |

Green có nhiều mẫu bằng 0 và 839 dự đoán thô âm (khoảng 11,65%), nhắc rằng Ridge không có ràng buộc đầu ra là số đếm không âm. Việc chặn về 0 đã thống nhất từ CV, không phải điều chỉnh sau khi nhìn test. Số đếm thật là số nguyên nhưng dự báo vẫn để số thực khi chấm.

**Theo giờ:** Yellow khó nhất lúc **22h**, MAE **36.018381**, tiếp theo **21h: 35.794131** và **18h: 33.030896**. Green khó nhất **18h: 2.992777**, tiếp theo **17h: 2.945522** và **16h: 2.907901**. Đây là giờ địa phương New York. Sai số tuyệt đối có thể tăng khi lượng đón tăng; không suy ra bản thân giờ đó là nguyên nhân gây lỗi hay chất lượng tương đối chắc chắn kém nhất.

**Theo vùng:** Yellow cao nhất ở vùng **132: 32.305307**, **138: 29.943277**, **161: 22.588669**. Green cao nhất ở **74: 3.530081**, **75: 2.597214**, **41: 1.901069**. Mã vùng là định danh; chưa gán nguyên nhân về sân bay, sự kiện hoặc đặc điểm địa lý khi chưa đối chiếu dữ liệu bổ sung.

**Theo mức nhu cầu thực:** ngưỡng lấy từ train là Yellow Q50 = **169**, Q90 = **344**; Green Q50 = **3**, Q90 = **16**. Nhóm tách rời: zero `y=0`; low `0<y≤Q50`; medium `Q50<y≤Q90`; high `y>Q90`.

| Dịch vụ | Nhóm | Số mẫu | MAE | RMSE | Mean error |
|---|---|---:|---:|---:|---:|
| Yellow | Zero | 48 | 8.252187 | 11.068349 | +8.252187 |
| Yellow | Low | 3.393 | 13.639961 | 21.274817 | +4.887692 |
| Yellow | Medium | 2.932 | 25.373628 | 33.855422 | −0.604691 |
| Yellow | High | 827 | 39.097109 | 52.036203 | −20.959837 |
| Green | Zero | 1.476 | 0.499848 | 1.016580 | +0.499848 |
| Green | Low | 2.362 | 1.374437 | 1.887039 | +0.515626 |
| Green | Medium | 2.755 | 2.277616 | 2.914045 | −0.257809 |
| Green | High | 607 | 4.734052 | 6.052887 | −1.028515 |

Cả hai có xu hướng dự báo dư ở nhóm nhu cầu thấp và thiếu ở nhóm cao; Yellow high thiếu trung bình khoảng **20,96 lượt/vùng–giờ**. Mean error toàn bộ gần 0 che khuất xu hướng này. Chia nhóm theo nhãn thực cũng có thể góp phần tạo mẫu hình trên, nên chưa quy riêng cho L2 hay khẳng định một cơ chế nguyên nhân. Ngưỡng Q90 lấy từ train nên nhóm high ở June không bắt buộc đúng 10% số mẫu June.

Một số mẫu lỗi lớn để minh họa, không loại khỏi phép chấm:

| Dịch vụ | Vùng | Thời điểm New York | Thực tế | Ridge | Sai số có dấu |
|---|---:|---|---:|---:|---:|
| Yellow | 138 | 26/06/2023 00:00 | 376 | 158.254696 | −217.745304 |
| Yellow | 236 | 02/06/2023 18:00 | 593 | 379.819941 | −213.180059 |
| Yellow | 138 | 25/06/2023 14:00 | 120 | 301.411810 | +181.411810 |
| Green | 74 | 11/06/2023 18:00 | 67 | 41.464658 | −25.535342 |
| Green | 75 | 29/06/2023 16:00 | 10 | 34.064674 | +24.064674 |
| Green | 74 | 18/06/2023 21:00 | 41 | 20.854897 | −20.145103 |

Các ví dụ cho thấy có cả thiếu và dư đáng kể. Muốn giải thích sự kiện hoặc thay đổi hành vi cần kiểm tra nguồn dữ liệu ngoài; các bảng hiện tại chỉ xác định nơi/thời điểm lỗi. Không sửa mô hình hoặc chặn ngoại lệ dựa trên các mẫu June này rồi tiếp tục gọi June là test độc lập.

### 8.6. Năm biểu đồ và cách đọc

Ba hình đầu dùng trong phần trình bày chính; hai hình sau dùng để giải thích chọn alpha và phân tích lỗi. Mỗi hình có hai ô: Yellow bên trái, Green bên phải. Hai dịch vụ dùng **thang dọc riêng** vì quy mô nhu cầu khác nhau; không so chiều cao trực tiếp giữa hai ô. Đơn vị MAE là lượt đón/vùng–giờ: ví dụ MAE = 2 nghĩa là trung bình độ lệch tuyệt đối khoảng 2 lượt mỗi mẫu. MAE càng thấp càng tốt. Cột bắt đầu từ 0; đọc nhãn số để thấy chênh lệch nhỏ.

**Hình 1 — F1 hay F2 tốt hơn trên validation tháng 5?** Trục ngang có hai bộ: F1 cơ bản và F2 mở rộng. Trục dọc là MAE; số trên mỗi cột là MAE đã lưu trong `validation.csv`. Cả hai ứng viên dùng tương tác và alpha riêng đã chọn bằng CV tháng 1–4, rồi fit trên toàn bộ train. Đây là so sánh hai pipeline ứng viên, không phải giữ nguyên alpha để đo riêng tác dụng của từng đặc trưng.

F2 thấp hơn F1: MAE Yellow từ **20,911 xuống 20,626**, giảm **1,37%**; Green từ **1,855 xuống 1,809**, giảm **2,47%**. Thông điệp khi báo cáo: “F2 được chọn bằng MAE validation thấp hơn, nhưng mức cải thiện khá nhỏ.” F2 nhiều đặc trưng hơn không bảo đảm luôn tốt hơn; chính validation cung cấp căn cứ lựa chọn ở đây.

![Validation tháng 5: MAE của F1 và F2](Ket_qua/Bieu_do/01_validation.png)

**Hình 2 — Ridge tốt hơn baseline bao nhiêu trên test tháng 6?** Mỗi ô có hai cột: baseline lag_168 (lấy số lượt cùng giờ tuần trước) và Ridge F2 + tương tác đã khóa. Hai cột được chấm trên cùng **7.200 mẫu/dịch vụ**; thấp hơn nghĩa là ít lỗi hơn. Số trên cột là MAE từ `test.csv`.

Yellow giảm từ **34,032 xuống 21,306**, tức **37,39%**; Green từ **2,489 xuống 1,824**, tức **26,72%**. Công thức `100 × (MAE_đối_chiếu − MAE_mới) / MAE_đối_chiếu` cũng được dùng cho F1/F2 ở hình 1. Phần trăm dương nghĩa là giảm lỗi, không phải “độ chính xác” của mô hình. Đây là kết quả toàn test, không dùng để chọn lại alpha hoặc bộ đặc trưng. RMSE vẫn ở mục 8.2; không đối chiếu điểm test June với điểm Linear trên May, và không quy toàn bộ cải thiện này cho L2 vì Ridge còn khác baseline về đầu vào và mô hình.

![Test tháng 6: MAE của Ridge và baseline lag 168](Ket_qua/Bieu_do/02_test_baseline.png)

**Hình 3 — Ridge có bám theo biến động thực tế không?** Trục ngang là **48 giờ liên tiếp từ 00h ngày 1/6 đến 23h ngày 2/6/2023**, giờ New York; trục dọc là số lượt đón tại một vùng trong từng giờ. Đường liền đậm là thực tế, đường đứt màu là Ridge. Hai đường gần nhau là dự báo sát; Ridge thấp hơn thực tế là dự báo thiếu, cao hơn là dư. Quan sát cả thời điểm và độ cao của đỉnh/đáy; hai đường cùng tăng giảm chưa đủ chứng minh sai số nhỏ.

Chọn vùng bằng tổng nhu cầu **train tháng 1–4** cao nhất, hòa thì lấy mã nhỏ nhất: **132 (Yellow)** và **74 (Green)**. Khoảng ngày cố định từ trước khi vẽ, không tìm đoạn test có kết quả đẹp; mỗi dịch vụ có đủ 48 mẫu. Đây chỉ là minh họa một vùng trong hai ngày, không đại diện cho toàn bộ test và không phải dự báo một lần cho cả 48 giờ. Các dự đoán vẫn được tạo theo quy trình từng giờ với lịch sử cập nhật ở mục 8.1. Dùng hình 2 để kết luận chất lượng tổng thể.

![Thực tế và Ridge trong 48 giờ cố định trên test](Ket_qua/Bieu_do/03_test_predictions.png)

**Hình 4 (bổ sung) — alpha được chọn như thế nào bằng CV?** Chỉ vẽ cấu hình **F2 + tương tác** của mỗi dịch vụ. Mỗi chấm là một alpha đã thử; trục dọc là MAE trung bình không trọng số của ba fold theo thời gian trên train tháng 1–4, đọc từ `cv.csv`. Nối các chấm giúp theo dõi xu hướng, không có nghĩa đã thử mọi alpha nằm giữa chúng. Trục ngang dùng thang log: khoảng cách bằng nhau tương ứng cùng tỷ lệ nhân alpha. Vạch đứt và chấm đậm đánh dấu alpha có MAE trung bình thấp nhất trong các ứng viên; hòa thì chọn alpha nhỏ hơn theo quy tắc đã nêu.

Yellow chọn **alpha = 3**, MAE CV khoảng **20,2886**; Green chọn **alpha = 1**, MAE khoảng **1,8902**. Hình giữ toàn bộ dải alpha đã thử; vùng alpha nhỏ khá phẳng nên các điểm gần tối ưu khó phân biệt bằng mắt. Đọc nhãn và bảng mục 4 để kiểm tra giá trị, không chọn lại bằng cảm quan. Trục dọc không bắt đầu từ 0: độ dốc nhìn thấy không trực tiếp cho biết mức cải thiện lớn hay nhỏ. Đây là chọn alpha trong train, không phải điểm validation tháng 5 hay test tháng 6; chưa chứng minh alpha là tối ưu tuyệt đối hoặc khác biệt có ý nghĩa thống kê.

![CV trên train: alpha và MAE trung bình của F2 tương tác](Ket_qua/Bieu_do/04_cv_alpha.png)

**Hình 5 (bổ sung) — giờ nào còn nhiều lỗi?** Trục ngang là 24 giờ trong ngày theo giờ New York; trục dọc là MAE. Mỗi điểm gộp **300 mẫu cùng giờ = 30 ngày × 10 vùng** trong test June, không phải một dự đoán riêng lẻ hay tổng lượt đón trong giờ đó. Đường màu liền là Ridge, đường xám đứt là baseline. Tại cùng một giờ, đường nào thấp hơn thì có lỗi trung bình nhỏ hơn. Đỉnh của đường Ridge cho biết các giờ có sai số tuyệt đối cao, chưa chỉ ra nguyên nhân hoặc sai số tương đối theo lượng đón.

Yellow có MAE Ridge cao nhất lúc **22h: 36,018**; Green lúc **18h: 2,993**. Ridge vẫn nhỉnh hơn baseline về MAE lúc **3–4h ở Yellow**, dù kết quả toàn test tốt hơn. Thông điệp: cải thiện tổng thể không bảo đảm thắng ở mọi nhóm giờ. Lỗi theo vùng, mức nhu cầu, hướng lệch và các phân vị vẫn ở mục 8.5 cùng `loi.csv`; không cần thêm hình cho mỗi bảng.

![Test tháng 6: MAE Ridge và baseline theo giờ](Ket_qua/Bieu_do/05_test_hour.png)

## 9. Kiểm chứng và giới hạn

Ridge độc lập với mã Linear và dùng scikit-learn **1.8.0**. Toàn bộ CV, bốn pipeline, bốn ứng viên May, hai mô hình June và phân tích OLS–Ridge được chạy lại trên phiên bản này. Giữ nguyên đặc trưng, fold, dải alpha và quy tắc lựa chọn; không dùng June để chỉnh mô hình. Bốn checkpoint được fit thực sự bằng 1.8.0, không chỉ đổi nhãn phiên bản hoặc tắt cảnh báo. Các kết quả được đối chiếu với bản trước khi bàn giao. Luồng chính có 21 file kết quả; phần bổ sung có một JSON và ba PNG, tổng 25 file và năm script Python.

Kiểm chứng bàn giao: 47 kiểm thử có sẵn của nhóm đạt trên scikit-learn1.8.0. Một môi trường sạch được cài đúng `requirements.txt` chung; bản sao bàn giao đổi toàn bộ file văn bản sang LF để mô phỏng dữ liệu trên Git. Cả bốn lệnh chính chạy được từ thư mục làm việc khác; bốn checkpoint nạp không có cảnh báo lệch phiên bản, dự đoán khớp sáu bảng đã lưu và cả tám hình vẽ được. Các phép kiểm tra dùng thư mục tạm tự dọn. So với kết quả trước: alpha không đổi, điểm CV/May/test và dự đoán khớp trong ngưỡng số học, 32 chỉ số độ nhạy hệ số trùng chính xác, tám PNG giữ nguyên từng byte.

## 10. Phân tích bổ sung trên F2 đã chọn: hàm cơ sở và chính quy hóa

### 10.1. Mục tiêu và phạm vi đối chiếu

Phần này trả lời ba câu hỏi: mở rộng hàm cơ sở có giúp dự báo hơn biểu diễn gốc không; thêm L2 trên **cùng ma trận đặc trưng** có thay đổi lỗi và độ nhạy hệ số không; phần dư của mô hình đã chốt còn cấu trúc gì? Kết quả tính được lưu trong `Ket_qua/chan_doan.json`, gồm từng alpha, từng fold, chỉ số so sánh, các vector hệ số và thống kê phần dư. Không tạo thêm file mô hình hay thư mục thí nghiệm.

Phạm vi là **F2 đã được chọn bằng validation ở mục 7**. F1 đã hoàn thành vai trò đối chiếu trong bước lựa chọn bộ đặc trưng; không triển khai thêm F1 cho phần này. Hai mức độ phức tạp cùng xuất phát từ **21 biến gốc của F2**: **base: 65 cột** và **interaction: 982 cột**, tính sau mã hóa và mở rộng. Đây là so sánh hai cách biểu diễn của F2, không phải chọn lại giữa F1 và F2. OLS và Ridge của từng biểu diễn nhận đúng cùng ma trận, cùng mục tiêu gốc, cùng intercept và quy tắc chặn dự đoán âm về 0 khi chấm điểm. Mỗi dịch vụ có hai biểu diễn × hai phương pháp để phân tích; các estimator này không lưu thành joblib và **không thay thế bốn pipeline chính**.

Biểu diễn tương tác chung khớp cách tạo của `RichLinearBasisV2` bên Linear với `slim_ts=True`, `hol_temp=True`, `n_knots=0`, `poly_core_deg=0` và các tương tác phân loại bật mặc định. Nó giữ các cột chính và thêm vùng×giờ, vùng×giờ×cuối tuần, thứ×giờ, vùng×thứ, vùng×giờ cao điểm, lễ×lag, lễ×nhiệt độ, vùng/giờ/cuối tuần×các biến lịch sử. Nhóm lịch sử được nhân gồm `lag_1`, `lag_24`, `lag_168`, `rolling_mean_24`. Có cả tích ba biến; không sinh mọi cặp một cách máy móc. Các tương tác hợp lý vì nhịp nhu cầu từng giờ có thể khác theo vùng, cuối tuần và ngày lễ. Đây vẫn là giả thuyết cần kiểm chứng bằng điểm ngoài train.

**Không dùng spline, đa thức, IRLS hoặc biến đổi mục tiêu.** Vì vậy bảng dưới là đối chiếu OLS–Ridge trên phần tương tác chung với Linear, không tái lập mô hình V2 tốt nhất của người 1 vốn còn những lựa chọn khác. Biểu diễn này cũng khác tương tác 1.051 cột của F2 trong luồng chính ở các mục trước. Khi trình bày phải ghi rõ đang nói đến luồng nào; không ghép các điểm của hai biểu diễn thành một kết quả.

Người 1 đã làm OLS; bình thường có thể dùng lại kết quả nếu toàn bộ điều kiện giống nhau. Ở đây cần fit một **OLS tham chiếu tối thiểu** vì bảng tổng hợp cũ không cung cấp đúng điều kiện kiểm soát trên. Không chạy lại lưới tối ưu hay toàn bộ bài của người 1. Lớp `LinearInteractions` được cài đặt ngay trong Ridge; kiểm tra đã đối chiếu chính xác toàn bộ ma trận train và ba fold của cả hai dịch vụ với Linear cấu hình trên, nhưng chạy phân tích không import code phần 1.

### 10.2. Liên hệ lý thuyết với code và cách chọn alpha

Gọi `Z` là ma trận đã biến đổi, `w` là các trọng số, `b` là intercept, dự báo thô là `Z w + b`. Nếu định nghĩa phần dư theo sách là `r = y − dự báo`, tổng bình phương sai số là `SSE = Σ r²`. OLS tối thiểu hóa SSE. Ridge tối thiểu hóa:

```text
J(w, b) = ||Z w + b − y||² + alpha × ||w||²
gradient_w = 2 Zᵀ(Z w + b − y) + 2 alpha w
gradient_b = 2 Σ(Z w + b − y)
```

Alpha là một số **chung cho các trọng số của một mô hình**; mỗi cột có trọng số riêng và `b` không bị phạt. Phạt L2 khuyến khích hệ số nhỏ hơn, giảm việc dùng các hệ số rất lớn để bù trừ nhau giữa những cột tương quan. Alpha quá lớn có thể làm mô hình thiếu khớp. Với cách viết SSE này, nếu chuyển sang MSE thì hệ số phạt tương đương phải đổi theo số mẫu; không so alpha giữa hai định nghĩa một cách trực tiếp.

Với `Zc, yc` đã trừ trung bình, nghiệm Ridge thỏa `(ZcᵀZc + alpha I)w = Zcᵀyc`; intercept được khôi phục từ các trung bình. OLS có nghiệm bình phương tối thiểu; khi các cột phụ thuộc tuyến tính, có thể dùng giả nghịch đảo và lấy nghiệm có chuẩn nhỏ nhất. Trong code, `fit_metrics` dùng `LinearRegression()` cho alpha = 0 và `Ridge(alpha=...)` cho alpha > 0. Thư viện giải bài toán số này; script **không tự chạy vòng lặp gradient descent**. Công thức gradient giúp giải thích vai trò L2, không phải mô tả một vòng cập nhật đang có trong code.

Preprocessing được fit riêng trên phần train của mỗi fold: mã hóa biến phân loại, xử lý và chuẩn hóa biến số theo pipeline chung. Tương tác được tạo sau preprocessing; không thêm bước chuẩn hóa riêng cho từng cột tương tác. Vì L2 phụ thuộc thang đo, kết luận hệ số chỉ áp dụng cho tọa độ này. Sau khi chọn alpha, preprocessing được fit lại trên toàn bộ tháng 1–4 để so sánh tháng 5.

`search_representation` dùng **ba fold mở rộng theo thời gian trong tháng 1–4** như luồng chính, không chia ngẫu nhiên. Mỗi alpha được fit trên phần train của từng fold và chấm trên phần thời gian tiếp theo; lấy MAE sau chặn âm trung bình ngang nhau giữa ba fold. Thử chín alpha coarse từ 0,0001 đến 10.000, rồi thử các hệ số nhân quanh alpha coarse tốt nhất theo `ridge_experiments.json`, bỏ giá trị trùng. Chọn alpha dương có MAE CV nhỏ nhất; hòa thì giữ ứng viên được xét trước. OLS được chấm cùng fold làm mốc, không tham gia chọn alpha dương. CV này không lồng nhau, nên điểm CV tốt nhất có thể lạc quan do đã dùng để chọn alpha.

Chốt alpha cho cả hai biểu diễn của từng dịch vụ **trước khi đọc nhãn tháng 5**. Tháng 5 dùng kiểm tra kết quả ngoài train, không tối ưu alpha thêm. Thí nghiệm bổ sung không fit/chấm ứng viên mới trên tháng 6, không refit trên tháng 5 và không đổi mô hình cuối. Test đã được xem ở các mục trước; các gợi ý từ chẩn đoán test cần tập thời gian mới để kiểm chứng.

### 10.3. Kết quả cùng biểu diễn: OLS so với Ridge

Các chỉ số dưới đều sau chặn âm. `Train MAE` là fit trên toàn bộ tháng 1–4; `CV MAE` là trung bình ba holdout theo thời gian, **không phải điểm của mô hình fit toàn train**. Tháng 5 không được dùng để fit hệ số.

| Dịch vụ | Biểu diễn | Phương pháp | Alpha | Train MAE | CV MAE | May MAE | May RMSE |
|---|---|---|---:|---:|---:|---:|---:|
| Yellow | Gốc, 65 cột | OLS | 0 | 23.207097 | 23.464602 | 24.555498 | 36.032871 |
| Yellow | Gốc, 65 cột | Ridge | 50 | 23.182301 | 23.388491 | 24.555485 | 36.062613 |
| Yellow | Tương tác chung, 982 cột | OLS | 0 | 18.563667 | 20.564194 | 20.915912 | 31.276012 |
| Yellow | Tương tác chung, 982 cột | Ridge | 2 | 18.628545 | 20.246173 | 20.856191 | 31.193787 |
| Green | Gốc, 65 cột | OLS | 0 | 2.078045 | 2.090003 | 2.029530 | 3.178764 |
| Green | Gốc, 65 cột | Ridge | 100 | 2.075335 | 2.086793 | 2.027140 | 3.177670 |
| Green | Tương tác chung, 982 cột | OLS | 0 | 1.740440 | 1.900775 | 1.807484 | 2.819557 |
| Green | Tương tác chung, 982 cột | Ridge | 1 | 1.745638 | 1.884407 | 1.802377 | 2.807722 |

Mở rộng tương tác giúp cả OLS lẫn Ridge giảm MAE CV và May so với gốc, hỗ trợ lý do dùng các hàm cơ sở này. Với cùng tương tác, Ridge làm MAE train tăng nhưng CV/May giảm: Yellow May giảm khoảng **0,059721 lượt/giờ/vùng (0,286%)**, Green giảm **0,005107 (0,283%)** so OLS. Mức cải thiện dự đoán do L2 nhỏ hơn nhiều so với thay đổi từ gốc sang tương tác. Chưa có kiểm định hay khoảng tin cậy để kết luận khác biệt nhỏ này có ý nghĩa thống kê.

Ở Yellow/base, MAE May gần như bằng nhau và **RMSE Ridge cao hơn OLS**. Không nên tuyên bố Ridge luôn thắng. Train MAE của Ridge/base có thể thấp hơn OLS vì OLS tối ưu **SSE trên dự đoán thô**, không tối ưu MAE sau chặn âm. So sánh đúng mục tiêu và đúng quy tắc chấm tránh hiểu nhầm điều này.

Các alpha mới **50/2 cho Yellow, 100/1 cho Green** thuộc thí nghiệm kiểm soát. Alpha cuối của luồng chính vẫn là **3/1** với biểu diễn tương tác cũ; điểm test và bốn joblib giữ nguyên. Hai mức 65/982 cột cho thấy hiệu quả của mở rộng đã chọn, chưa là khảo sát đầy đủ mọi mức độ phức tạp hay mọi hàm cơ sở.

### 10.4. Hệ số có bớt nhạy khi dữ liệu train thay đổi không?

Độ lớn hệ số và độ ổn định hệ số là hai câu hỏi khác nhau. Một mô hình có hệ số nhỏ chưa chắc ít dao động khi thay dữ liệu. `coefficient_sensitivity` thực hiện phép đo riêng:

1. Fit preprocessing và hàm cơ sở trên toàn bộ train tháng 1–4, giữ cố định cùng tên cột và thang đo.
2. Lần lượt bỏ **ngày 8–14 của tháng 1, 2, 3, 4**, tạo bốn tập train còn lại. Mỗi lần chỉ bỏ một tuần của một tháng; các biến lag của những hàng còn lại được giữ theo lịch sử quan sát sẵn có, không xây dựng lại chuỗi sau khi bỏ tuần.
3. Giữ alpha đã chọn bằng CV, fit lại riêng estimator OLS và Ridge trên từng tập còn lại. Không dùng May/June trong phép đo này.
4. Tính độ lệch chuẩn của từng hệ số qua bốn lần fit (`ddof=0`), rồi lấy **RMS SD = căn trung bình bình phương các độ lệch chuẩn**. Số nhỏ hơn nghĩa là dao động tuyệt đối trung bình trên cùng tọa độ nhỏ hơn.

Mỗi dịch vụ có 27.110 hàng train. Các lần bỏ tuần tháng 1/2/4 loại 1.680 hàng, còn 25.430; tháng 3 loại 1.670, còn 25.440 do tuần có chuyển giờ mùa hè. JSON lưu đủ số hàng từng lần, hệ số tham chiếu toàn train, bốn vector hệ số, RMS SD, SD lớn nhất và độ dịch chuyển L2 trung bình so với hệ số toàn train.

| Dịch vụ | Biểu diễn | Chuẩn L2 OLS → Ridge, fit toàn train | RMS SD OLS | RMS SD Ridge | Ridge / OLS |
|---|---|---:|---:|---:|---:|
| Yellow | Gốc | 96,849618 → 94,585690 | 0,503755 | 0,462258 | 91,8% |
| Yellow | Tương tác chung | 572,366920 → 466,374733 | 1,651249 | 1,020443 | 61,8% |
| Green | Gốc | 5,832331 → 5,550958 | 0,033190 | 0,027577 | 83,1% |
| Green | Tương tác chung | 77,258344 → 58,810155 | 0,137512 | 0,115603 | 84,1% |

Ví dụ tương tác lễ×lag_24 của Yellow có SD giảm **8,055614 → 6,336181**; vùng 74×giờ 8 của Green giảm **0,907431 → 0,550611**. Tám cột minh họa trong JSON được chọn theo SD của OLS trên train, sau đó nhìn đúng các cột ấy ở Ridge, không chọn cột theo kết quả test.

Trong bốn phép nhiễu đã chọn, L2 làm giảm cả độ lớn hệ số và dao động tuyệt đối tổng hợp. Đây là **độ nhạy estimator có điều kiện khi giữ cố định preprocessing**, không phải độ ổn định toàn bộ pipeline khi dữ liệu triển khai thay đổi. Bốn tuần không phải mẫu độc lập, ngẫu nhiên hay đại diện mọi biến động; RMS SD không phải sai số chuẩn thống kê. Chuẩn hóa đã dùng toàn train nên không dùng thí nghiệm này làm điểm dự báo ngoài mẫu.

One-hot đầy đủ và các tương tác tạo phụ thuộc tuyến tính: một số bộ hệ số OLS có thể cho cùng dự đoán; thư viện chọn một nghiệm bình phương tối thiểu. Đổi mã hóa/thang đo có thể đổi chuẩn và độ nhạy hệ số. Vì vậy chỉ đối chiếu OLS–Ridge **trong cùng biểu diễn**, không diễn giải hệ số lớn là quan trọng hơn về nhân quả, không suy ra chuẩn hệ số nhỏ bảo đảm dự báo tốt. Ridge thường co hệ số nhưng không tạo tính thưa có chủ đích như LASSO. Phần so sánh tính thưa giữa OLS/Ridge/LASSO cần phối hợp với người phụ trách LASSO trên cùng biểu diễn và quy trình chấm.

### 10.5. Phần dư test trước và sau chặn âm

Phần này chỉ đọc hai parquet dự đoán June đã có, mỗi dịch vụ **7.200 mẫu**. Để nhất quán với bảng lỗi trước, đặt **sai số e = dự đoán − thực tế**: e > 0 là dự báo dư, e < 0 là dự báo thiếu. Nếu dùng định nghĩa residual `y − dự đoán` trong công thức học ở mục 10.2 thì dấu đổi lại; MAE, RMSE và tương quan theo độ trễ không đổi. Không trộn hai quy ước khi giải thích bias.

| Dịch vụ | Dự đoán | MAE | RMSE | Sai số trung bình |
|---|---|---:|---:|---:|
| Yellow | Thô | 21.340785 | 31.502429 | −0.329871 |
| Yellow | Chặn âm về 0 | 21.306289 | 31.494187 | −0.295374 |
| Green | Thô | 1.860511 | 2.784962 | +0.049727 |
| Green | Chặn âm về 0 | 1.823972 | 2.778131 | +0.086265 |

Có **82 dự đoán âm ở Yellow, 839 ở Green**. Với nhãn lượt đón không âm, thay dự đoán âm bằng 0 không thể tăng sai số tuyệt đối hay bình phương của từng mẫu; đây là tác dụng của hậu xử lý, không phải L2 được học tốt hơn. Green giảm MAE/RMSE nhưng bias dương tăng: cải thiện độ chính xác và đưa sai số trung bình gần 0 không phải cùng mục tiêu. Cần nhìn cả dự đoán thô để chặn âm không che mất hành vi mô hình.

`residual_diagnostics` còn tính **tương quan Pearson giữa e_t và e_(t−k)** tại k = 1, 2, 3, 6, 12, 24, 48, 168 giờ, riêng từng vùng. Mỗi vùng có 720 giờ liên tiếp; lag k dùng 720−k cặp. Sắp xếp giờ, kiểm tra trùng/thiếu giờ, không ghép cuối vùng này với đầu vùng khác. Chuỗi sai số hằng không xác định được tương quan thì lưu `null`. Đây là tương quan của hai chuỗi dịch theo độ trễ, không dùng cách chuẩn hóa của đồ thị ACF truyền thống, không kèm khoảng tin cậy/kiểm định.

| Dịch vụ | Lag | Trung vị tương quan thô qua 10 vùng | Trung vị sau chặn âm |
|---|---:|---:|---:|
| Yellow | 1 giờ | 0,058615 | 0,058383 |
| Yellow | 24 giờ | 0,113434 | 0,113693 |
| Yellow | 168 giờ | 0,108077 | 0,107847 |
| Green | 1 giờ | 0,123503 | 0,120669 |
| Green | 24 giờ | 0,072145 | 0,069939 |
| Green | 168 giờ | 0,122876 | 0,116861 |

Các giá trị không bằng nhau giữa vùng; chẳng hạn Yellow sau chặn âm ở lag 168 nằm từ **−0,192637 đến +0,296140**. Có dấu vết liên hệ theo thời gian ở một số vùng/lag, nhưng không kết luận mọi vùng đều còn chu kỳ hoặc tương quan có ý nghĩa thống kê. Gộp trung vị chỉ tóm tắt mô tả, không thay bản đồ từng vùng. Đây là chẩn đoán hạn chế của mô hình đã chốt; không dùng nó để chỉnh alpha trên chính test.

### 10.6. Cách đọc ba hình bổ sung

**Hình 6 — Chính quy hóa và độ nhạy hệ số.** Hàng trên Yellow, hàng dưới Green; vàng là biểu diễn gốc, xanh là tương tác chung. Cột trái: trục ngang alpha theo log, trục dọc MAE CV, thấp hơn tốt hơn; chấm lớn là alpha đã chọn, đường chấm ngang là OLS cùng màu. Đường nối không có nghĩa đã thử mọi alpha ở giữa; vùng gần tối ưu khá phẳng nên xem số ở bảng 10.3/JSON. Cột giữa: trục dọc là chuẩn L2 hệ số trung bình ba fold, alpha tăng làm chuẩn giảm; **không dùng chuẩn nhỏ nhất để chọn mô hình** vì alpha rất lớn làm lỗi tăng. Hai cột này là trung bình CV, khác chuẩn toàn train trong bảng 10.4. Cột phải: RMS SD của Ridge tính theo phần trăm OLS cùng biểu diễn; 100% là dao động bằng OLS, thấp hơn là ít dao động tuyệt đối hơn trong phép bỏ tuần đã mô tả. Không đọc 61,8% thành độ chính xác 61,8% hay MAE giảm 38,2%.

![L2 và độ nhạy hệ số trên train, không phải điểm test](Ket_qua/Bieu_do/06_regularization.png)

**Hình 7 — Sai số theo mức dự báo.** Hàng là dịch vụ; cột trái dự đoán thô, cột phải đã chặn âm. Trục ngang là lượt đón dự báo, trục dọc e = dự đoán − thực tế. Mỗi ô lục giác gom các mẫu gần nhau; màu đậm nghĩa là nhiều mẫu, đọc số theo thanh màu log của từng ô hình, không so độ đậm trực tiếp giữa các ô. Đường ngang 0 là dự báo đúng; điểm trên/dưới lần lượt là dư/thiếu. Đường cam là sai số trung bình trong tối đa mười nhóm phân vị theo dự đoán; không phải đường hồi quy hay khoảng tin cậy. Đường cam gần 0 không chứng minh mọi sai số nhỏ, vì lỗi dư/thiếu có thể triệt tiêu. Đám mây rộng hơn ở một số mức dự báo gợi ý độ phân tán không đồng đều, chưa là kiểm định phương sai. Tại x = 0 sau chặn âm, nhiều dự đoán thô khác nhau bị gom về 0, cần đọc cùng hình bên trái.

![Sai số theo giá trị dự báo, trước và sau chặn âm](Ket_qua/Bieu_do/07_residuals.png)

**Hình 8 — Liên hệ thời gian của sai số theo vùng.** Hàng là mã vùng, cột là những lag giờ được chọn, **không phải các giờ liên tiếp với khoảng cách đều**. Thanh màu dùng cùng khoảng −1 đến 1 cho bốn ô hình: đỏ là tương quan dương (sai số hai thời điểm có xu hướng cùng chiều so với trung bình), xanh là âm, gần trắng là gần 0. Ví dụ ô hàng vùng 236, cột 24 của Yellow cho biết mối liên hệ sai số cùng vùng cách một ngày. Hình không biểu diễn MAE; vùng đỏ hơn không tự động là vùng dự báo kém hơn. Gần trắng ở các lag đã xét cũng không chứng minh toàn bộ sai số độc lập, vì còn lag khác và các dạng phụ thuộc khác.

![Tương quan Pearson của sai số theo độ trễ trong từng vùng](Ket_qua/Bieu_do/08_residual_time.png)

### 10.7. Chạy lại và giới hạn bàn giao

Chạy từ gốc repo: `python Mo_hinh/02_Ridge_Regression/analyze_ridge.py`. Nếu chưa có chẩn đoán: chạy CV/train/May trên F2, đọc dự đoán June cũ rồi xuất một JSON và ba PNG. Khi đã có `chan_doan.json`: đọc trực tiếp phần `data`, **không fit lại**. Mã hiện tập trung vào tính toán và lưu kết quả, không còn kiểm tra hash mã/dữ liệu/JSON/PNG. Các kiểm tra có ý nghĩa với phép tính phần dư vẫn giữ: không trùng giờ, giá trị hợp lệ và chuỗi liên tiếp trong từng vùng.

Bản bàn giao hiện tại chỉ lưu dữ liệu cần cho thí nghiệm; đã bỏ `source_revision`, `refactor_revision` và các hash/biên nhận cũ khỏi JSON. Điều này tránh chặn lệnh khi mã được rút gọn hoặc Git đổi kiểu xuống dòng CSV giữa LF và CRLF.

Các lần kiểm chứng trước đã đối chiếu nghiệm Ridge nhỏ tính tay, OLS, cách bỏ tuần, tách vùng khi tính tương quan, thiếu/trùng giờ, chuỗi hằng và hiệu ứng chặn âm. Cơ chế từ chối JSON/PNG/artifact bị sửa từng được kiểm thử, nhưng đã được bỏ khỏi runner hiện tại để tối giản code. Kiểm tra độc lập đã chặn import/đọc code Linear và đọc dữ liệu June gốc trong lúc chạy phân tích đầy đủ. Các phép tính và kết quả được giữ nguyên; các kiểm thử tạm được dọn sau chạy, giữ bộ kiểm thử có sẵn của nhóm.

Phần Ridge bổ sung được bằng chứng về hai mức mở rộng, so sánh kiểm soát OLS–Ridge và độ nhạy hệ số, đồng thời nêu phần dư còn hạn chế gì. Báo cáo chung vẫn cần thống nhất cùng biểu diễn với LASSO để kết luận đầy đủ về cả ba phương pháp và tính thưa. Không dùng bảng tham chiếu Linear V2 đầy đủ để quy toàn bộ chênh lệch cho L2; không tuyên bố mô hình bổ sung tốt hơn trên test khi chưa có một tập thời gian mới chưa được xem.

Code hiện giữ phần lõi: tạo đặc trưng → CV chọn alpha → fit train → chọn bằng May → chấm test → phân tích/vẽ hình. Đã bỏ các hàm hash, biên nhận nhiều tầng, đối chiếu lại CSV/metadata, nguồn dữ liệu và tham số mô hình. `write_tables`/`write_json` chỉ ghi file; `load_results` kiểm tra trạng thái hoàn tất. Giữ kiểm tra tháng/dịch vụ trong loader, fold chỉ nằm trong train, nhãn May giống nhau giữa F1/F2 và chuỗi thời gian hợp lệ khi tính tương quan phần dư. Kết quả có sẵn được đọc trực tiếp; khi CV/validation/test bị dừng giữa chừng, dùng thư mục mới để chạy lại.

**Lần chuyển sang scikit-learn 1.8.0 tạo lại đủ 25 file kết quả.** Không yêu cầu byte giống bản 1.7.2: checkpoint và run_id được tạo mới. Đối chiếu các alpha, điểm CV/May/test và dự đoán để kiểm tra ý nghĩa số liệu. Runner không tự phát hiện file bị sửa hoặc thay đổi dữ liệu/cách học; khi thay dữ liệu, đặc trưng hay cấu hình thì chạy thí nghiệm mới vào thư mục khác. Các kiểm thử tạm được dọn sau chạy.

Ridge có thể khớp train kém hơn OLS nhưng điều đó chưa chứng minh khái quát tốt hơn; cần nhìn validation/test cùng điều kiện. Mô hình F2 được chọn tốt hơn baseline lag_168 trên test này; riêng phép so với baseline không tách được đóng góp L2 vì đầu vào và mô hình cũng khác. Mục 10 đối chiếu OLS–Ridge trên cùng biểu diễn F2 để khảo sát L2 bằng train/CV/May, không chấm thêm các ứng viên này trên June. Bỏ bộ trung gian giúp bài gọn nhưng không còn đo riêng phần lợi ích của lịch trước khi thêm thời tiết. Không thay mô hình dựa trên lỗi June rồi tiếp tục gọi June là test độc lập.

Môi trường tạo kết quả: Python3.12.6, numpy2.3.4, pandas2.3.3, scikit-learn1.8.0, scipy1.16.2, pyarrow23.0.1, joblib1.5.2, threadpoolctl3.6.0, matplotlib3.9.2. `requirements.txt` chung đã quy định scikit-learn1.8.0. Máy đã đủ thư viện có thể cập nhật bằng `python -m pip install scikit-learn==1.8.0`; máy mới dùng `python -m pip install -r requirements.txt`. Không nạp checkpoint 1.7.2 của bản cũ để thay cho bốn checkpoint 1.8.0 hiện tại.
