# TaxiScope — bàn giao web BTL_ML

Ứng dụng desktop cho nhóm phân tích số lượt đón tại New York. Câu hỏi chính là vùng nào đông, mô hình dự báo thừa hoặc thiếu bao nhiêu, vào giờ nào. Web chỉ dùng **Random Forest V2 – F1** với hai pipeline riêng cho Yellow và Green. Màn hình Điều phối dùng kết quả lịch sử hoặc chạy **dự báo một giờ từ CSV** để chia số xe có hạn giữa 10 vùng. Web không huấn luyện, không kết nối nguồn trực tiếp và không tự gửi lệnh cho tài xế.

## Chạy từ thư mục gốc

Dùng môi trường Python đã có. Trên máy phát triển đã thử Python 3.13.5, pandas 2.3.3, numpy 2.4.2, pyarrow 23.0.1 và tzdata 2025.3 theo [requirements.txt](../requirements.txt). Cần trình duyệt desktop mới có JavaScript và hỗ trợ `dialog`, SVG, Intl. Không cần tài khoản, mạng, Node, skill, file raw hoặc joblib để xem dữ liệu lịch sử. Chạy dự báo CSV còn cần scikit-learn 1.8.0, joblib 1.5.3 và phụ thuộc tương ứng trong môi trường dự án.

```powershell
.\.venv\Scripts\python.exe -B -X utf8 web/server.py
```

Mở [http://127.0.0.1:8765/](http://127.0.0.1:8765/). Thêm `--port 8766` nếu cổng bận. Dừng với Ctrl+C. Trên máy khác thay đường dẫn Python bằng trình thông dịch có các thư viện trên. Không mở trực tiếp HTML qua file://. Máy chủ chỉ lắng nghe loopback, không có xác thực, không dùng cho triển khai công khai.

## Luồng làm việc đã có

- Mặc định xem Yellow Taxi ngày 02/06/2023, 10 vùng, Random Forest V2. Ngày này có sai lệch rõ lúc 18h. Đây là ví dụ để đọc biểu đồ. Chọn **Cả tháng** để đối chiếu điểm công bố.
- Bộ lọc dịch vụ, tháng, ngày và vùng đi theo URL. Đổi dịch vụ bỏ vùng cũ. Ngày 31 tháng 5 chuyển sang cả tháng khi đổi sang tháng 6. Đặt lại đưa bộ lọc về ví dụ ban đầu trên màn hình hiện tại.
- **Tổng quan** gồm tổng lượt, MAE, RMSE kèm chỉ số phụ (`R²`, `WAPE`, `R²` trung bình vùng và `% giảm MAE` so với cùng giờ tuần trước `lag_168`), nút chuyển nhanh **Xem cả tháng**, đồ thị theo giờ/ngày có nút **So tuần trước**, điểm bám con trỏ và tooltip hiện chênh lệch có dấu. Tab vào đồ thị, dùng phím mũi tên, Home, End, Esc.
- **Xếp hạng vùng** luôn so sánh cả 10 vùng theo Thực tế, Dự báo, MAE hoặc **WAPE (%)**. Bảng nhiệt theo giờ bổ sung chế độ **Thừa / Thiếu** (thang màu hai cực) và cho phép bấm trực tiếp vào bất kỳ ô `(vùng, giờ)` nào để mở nhanh màn hình **Điều phối** đúng giờ đó.
- **Bảng dữ liệu** hiển thị thêm cột `Tuần trước (lag_168)`, lọc theo trạng thái (`Mọi mẫu`, `Dự báo thiếu`, `Dự báo thừa`, `Thực tế bằng 0`) và sắp theo thời gian, thực tế hoặc sai số, mỗi trang 24 dòng.
- [**So sánh**](http://127.0.0.1:8765/?view=compare&day=0) đối chiếu RF V2 – F1 với lượt đón thực tế trong phạm vi đã lọc. Chọn tên vùng để chuyển từ 10 vùng sang 24 khung giờ. Các thanh hướng sang trái chỉ dự báo thiếu, sang phải chỉ dự báo thừa. Thang đo thay đổi theo độ lệch trung bình lớn nhất về trị tuyệt đối trong bảng. Khi chọn cả tháng, dòng 18h gồm tất cả các ngày lúc 18h của vùng đó.
- CSV của **So sánh** có một dòng tổng hợp rồi đến từng vùng hoặc từng giờ. WAPE là tổng sai số tuyệt đối chia tổng lượt thực tế theo phần trăm. R² dùng trung bình thực tế của từng nhóm làm mốc. Mẫu số bằng 0 thì chỉ số tương ứng hiện dấu gạch ngang và để trống trong CSV. Với từng giờ của một vùng trong một ngày, chỉ có một mẫu nên R² luôn để trống.
- **Xuất CSV** ở Tổng quan và Bảng dữ liệu xuất toàn bộ mẫu đã lọc, kể cả ngoài trang hiện tại (kèm `lag_168`). UTF-8 BOM, phân cách bằng dấu phẩy, dấu chấm thập phân. Nguồn dữ liệu cho biết đường dẫn tương đối, mã lượt chạy và cảnh báo.

## Điều phối theo giờ

- [Thử trên lịch sử](http://127.0.0.1:8765/?view=plan). Có **biểu đồ nhu cầu xe 24 giờ trong ngày** so với đường ngưỡng `Tổng xe sẵn sàng` và các nút khung giờ tiêu biểu (`08:00`, `12:00`, `18:00`, `22:00`); bấm vào cột giờ bất kỳ để mở nhanh phương án. Chỉ dùng dự báo làm căn cứ phân bổ; bấm **Xem thực tế** để đối chiếu sau, giữ nguyên phương án.
- [Chạy với CSV](http://127.0.0.1:8765/?view=plan&mode=upload). Hỗ trợ **kéo thả CSV**, chạy mẫu hoặc tải mẫu và nạp tệp riêng. Sau khi chạy, có bảng **Thử kịch bản giờ gần nhất (What-If)** để sửa nhanh số lượt giờ cuối của 10 vùng và chạy lại trực tiếp RF V2.
- Nhập tổng số xe sẵn sàng, lượt đón mỗi xe/giờ, tỷ lệ thị phần (%) và **Biên dự phòng cao điểm (0–30%)** để phòng rủi ro RF V2 dự báo thấp hơn đỉnh thực tế. Mặc định minh họa 120 xe Yellow hoặc 12 xe Green, 2 lượt/xe, 10% và 0% biên dự phòng; các giả định được lưu cục bộ trên trình duyệt theo từng dịch vụ (`localStorage`) và xóa khi bấm Đặt lại bộ lọc.
- Bảng phân bổ hiển thị thêm thanh **Đáp ứng (%)** theo vùng, tự sinh **Gợi ý luồng điều chuyển** (ghép cân bằng số lượng từ vùng dư và xe chưa phân công sang vùng thiếu, chưa tính quãng đường), kèm nút **Sao chép ca**, **In phiếu** (định dạng in A4) và **Xuất CSV** phương án (không lưu nhãn thực tế).
- Quy tắc trong `static/dispatch.js` lấy lượt dự báo nhân tỷ lệ thị phần (và biên dự phòng nếu có), chia cho năng suất và làm tròn lên từng vùng. Nếu thiếu, chia số xe theo tỷ trọng, lấy phần nguyên rồi phân xe còn lại theo phần dư giảm dần, hòa thì ưu tiên dự báo cao hơn rồi ID nhỏ hơn. Nếu đủ thì giữ phần thừa dự phòng. Không tính di chuyển, xe bận, chi phí hay biến động trong giờ. Cần người điều phối kiểm tra tính khả thi. Chưa có bằng chứng giảm thời gian chờ.

### Dữ liệu cho dự báo từ CSV

`GET /sample/{yellow|green}.csv` tạo tệp mẫu và `POST /forecast/{yellow|green}` nhận thân text/csv UTF-8 tối đa 2 MiB từ trang cùng nguồn. Không gửi dữ liệu cá nhân. CSV đúng tiêu đề `service_type,target_hour,zone_id,pickup_count`, dịch vụ yellow hoặc green, giờ tròn ISO 8601 có UTC offset New York theo mùa, vùng của bước 5 và số đếm nguyên không âm. Mỗi giờ liên tục phải có đúng 10 vùng, đủ cả 0 đã xác nhận. Tệp mẫu có 168 giờ, không bắt buộc độ dài này. Không lưu tệp nhập trên máy chủ.

`forecast.py` dựng F1 cho toàn bộ giờ từ 00h 01/05/2023 đến giờ ngay sau CSV. Đọc 168 giờ cuối tháng 4 để tạo các độ trễ ban đầu, sau đó dùng số liệu tháng 5–6 của bước 5 **chỉ đến trước giờ đầu CSV**. Từ giờ đó trở đi dùng hoàn toàn số liệu trong tệp nhập. Không điền giờ bị thiếu. Giờ đầu CSV phải từ 00h 01/05 đến 00h 01/07/2023. Để dự báo sau tháng 6, cần cung cấp liên tục từ 00h 01/07/2023 hoặc sớm hơn. Mô hình gốc không xử lý được giờ lặp mùa thu, nên dừng trước 01h UTC−5 ngày 05/11/2023. Không thể dùng độc lập một tuần gần đây để dự báo hiện tại. Chưa kiểm chứng chất lượng sau tháng 6.

Giữ nguyên `Mo_hinh/04_Random_Forest/rf_v2`, gồm mã và hai pipeline `Ket_qua/{Yellow|Green}/20261214T104804Z_3d7f77ea/pipeline.joblib`. Đối chiếu SHA-256 cố định từ `Test_thang_6/manifest.json` trước khi nạp. Chỉ dùng checkout tin cậy. Gọi hàm nạp của dự án, truyền chuỗi F1 đầy đủ vào predict và lấy 10 dòng cuối. Không fit hoặc sửa dự báo. Không trả kết quả của mô hình khác khi lỗi.

## Kiến trúc và dữ liệu

`server.py` dùng thư viện chuẩn, phục vụ 5 tài nguyên tĩnh, các tuyến CSV nêu trên và GET `/api/{yellow|green}/{5|6}`. `data.py` độc lập với mã ML. Mỗi yêu cầu đọc các tệp của một dịch vụ và tháng. `static/app.js` chỉ giữ lát dữ liệu hiện tại, lọc và tính thống kê tại trình duyệt. Tải lại trang khi thay tệp. `static/index.html` và `static/style.css` không dùng CDN hoặc gói cài ngoài. Không ghi dữ liệu vào repo.

- Nguồn [NYC TLC](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page). 10 vùng cho mỗi dịch vụ cố định theo tháng 1, không thể suy rộng toàn NYC. ID là khóa. Tên hiển thị đối chiếu [bảng Taxi Zone Lookup](https://huggingface.co/datasets/rrojo/example002/blame/main/taxi%2B_zone_lookup.csv), rút gọn tên Penn Station. Không có ranh giới địa lý trong bộ dữ liệu tích hợp.
- Train tháng 1–4/2023. Validation tháng 5 có 7.440 dòng/dịch vụ, test tháng 6 có 7.200. Giờ đích America/New_York, cả hai tháng là UTC−4. Kết quả dự báo trước một giờ có dùng lịch sử đã quan sát. Tổng trong ngày không phải dự báo được phát trước cả ngày.
- Nguồn thực tế và danh sách vùng ở `Chuan_bi_chung/05_Chia_tap_va_tien_xu_ly/Ket_qua`. Các số 0 có cờ `assumed_zero_source_complete` được giữ theo quy tắc bước 2. Không tự điền dòng thiếu. Phần lịch sử có 12 tệp đầu vào riêng biệt đã được Git theo dõi tại HEAD `e8fee854437f84c470f482474a517dcccb062d65`.

| Nguồn trong Mo_hinh | Dự báo | Điểm đối chiếu |
|---|---|---|
| 04_Random_Forest/rf_v2/Ket_qua | Lượt `20261214T104804Z_3d7f77ea` tháng 5, `Test_thang_6` tháng 6 | validation_metrics.json, metrics.csv |

Adapter kiểm tra dịch vụ, múi giờ, lưới giờ × vùng đầy đủ và duy nhất, giá trị hữu hạn, nhãn, sai số đã lưu và MAE/RMSE toàn tháng. Lỗi nhãn, dự báo hoặc bảng điểm chặn lát dữ liệu đang xem. Đây là đối chiếu artifact, không tái lập huấn luyện hoặc xác minh độc lập lịch sử huấn luyện. API trả mảng theo giờ tăng dần rồi ID tăng dần. Chỉ số `i = ((ngày - 1) × 24 + giờ) × 10 + vị trí vùng`, vị trí từ 0. Không dùng lịch này cho tháng đổi giờ mùa hè nếu chưa sửa hợp đồng.

Sai số là `y_pred − pickup_count` trên từng vùng–giờ, dùng `y_pred` lưu sẵn, không chặn hay làm tròn lại. MAE là trung bình trị tuyệt đối, RMSE là căn trung bình bình phương. Điểm tính trước khi cộng gộp. Kiểm tra nhanh tháng 6 với cả 10 vùng, Yellow có 1.284.758 lượt, MAE RF 19,7533. Green có 41.641 lượt, MAE RF 1,7385.

## Khi thành viên khác tự thêm mô hình

Bản bàn giao của Nam chỉ kết nối RF V2 – F1. Điểm trong So sánh tính từ các dự báo đã lưu và nhãn bước 5. Thí nghiệm bốn mô hình trong `Mo_hinh/So_sanh_co_ban` sử dụng RF V1 và có phạm vi riêng. Web không đọc bảng đó.

1. Trong `data.py`, khai báo tệp của mô hình mới theo dịch vụ và kỳ có kết quả. Căn chỉnh từng cặp `target_hour`, `zone_id` với lưới thực tế, kiểm tra nhãn và điểm đã công bố. Trả dự báo, mã lượt chạy và nguồn theo cùng một khóa mới trong `predictions`, `runs`, `sources`. Nếu thiếu kết quả, báo rõ phạm vi thiếu và giữ các mô hình còn dữ liệu hoạt động.
2. Trong `static/app.js`, mở rộng `prepare`, `compare`, `comparisonCSV` và `sources` cho khóa mới. Dùng `score` trên cùng tập mẫu cho từng mô hình. Chỉ so sánh khi cùng dịch vụ, kỳ, vùng, giờ, nhãn và chân trời dự báo. Ghi rõ tập validation hay test. Màn hình Điều phối cần quy trình dự báo riêng nếu muốn hỗ trợ mô hình mới từ CSV.
3. Bổ sung đối chiếu bảng điểm trong `test_data.py` và cập nhật kiểm thử một mô hình trong `test_browser.cjs` khi thêm mô hình thứ hai. Thử thiếu tệp, sai nhãn, chọn vùng và đối chiếu CSV trước khi bàn giao.

## Thiết kế và kế hoạch tiếp tục

Ưu tiên desktop 1280–1920 px, bộ lọc luôn ở trên số liệu, cùng phạm vi giữa các màn hình. Giữ nền sáng, số thẳng cột, vàng taxi cho thao tác chính và thứ hạng, đường xanh liền cho thực tế, cam đứt cho dự báo. Có số và bảng để đọc được khi không phân biệt màu. Chữ hệ thống hỗ trợ tiếng Việt. Không dùng ảnh trang trí, bản đồ giả hoặc nhãn trực tiếp. Tham khảo cách [RideCasts](https://ridecasts.com/) đặt vùng cạnh thời gian, [TSF](https://tsfdemand.com/nyc) tách dự báo và quan sát, [dashboard Tableau của Chris316-git](https://github.com/Chris316-git/nyc_taxi_demand_analysis_dashboard) liên kết bảng nhiệt, thứ hạng và sai số. NexaFleet chỉ là mockup.

Còn lại theo thứ tự ưu tiên

1. Kiểm tra với người sử dụng và trình đọc màn hình thực. Mở rộng kiểm thử trình duyệt khác. Bảng nhiệt ở cửa sổ hẹp vẫn cần cuộn.
2. Các thành viên tự kết nối kết quả của mình theo hướng dẫn trên. Phiên bản này dùng RF V2 – F1 trên cả bốn màn hình.
3. Nếu mở rộng kỳ, thêm nguồn cụ thể và test lưới thời gian trước khi mở bộ lọc. Với bản đồ cần nguồn hình học được phép dùng, ghép đúng zone_id. Với dự báo mới cần quy trình và kiểm chứng riêng. Báo Nam trước mọi thay đổi mã ML.

## Kiểm thử

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s web -v
node --check web/static/app.js
node --check web/static/dispatch.js
# Chỉ khi đã có Node, Playwright và Edge. Chạy máy chủ trước ở terminal khác.
$env:NODE_PATH = "$env:APPDATA/npm/node_modules/@playwright/cli/node_modules"
node web/test_browser.cjs
```

Máy khác có thể bỏ NODE_PATH nếu `require("playwright")` đã hoạt động hoặc đặt nó trỏ tới thư mục chứa module có sẵn. `PORT` chọn cổng, `BROWSER_CHANNEL` mặc định msedge. Đã chạy trên Windows, Node 24.12.0 và Playwright 1.66.0-alpha-2026-11-18. 10 bài Python đạt, gồm đủ 4 bộ dự báo RF V2, kiểm tra tháng 6, tính liên tục qua tháng 7, khóa mô hình, tệp sai và lỗi giả lập trong bộ nhớ. Dựng lại F1 từ số đếm trước từng giờ cho cả 29.280 mẫu tháng 5–6 khớp chính xác dự báo RF V2 lưu sẵn. Đây là kiểm tra tính nhất quán, không phải đánh giá trên kỳ mới. Bộ Edge đạt với chia xe khi thiếu/đủ/dư, chặn tổng không hợp lệ, chạy mẫu, tải và nạp lại CSV, bộ lọc, điều hướng, phân trang, CSV, bàn phím, hộp thoại, 7 độ rộng 320–1920 px và 4 trạng thái lỗi. Không có kiểm định WCAG toàn diện. Xem [hồ sơ 5 skill](SKILLS.md) để tái lập công cụ thiết kế.

## Theo dõi thay đổi khi làm việc nhóm

Git theo dõi các tệp web đã có trong bản bàn giao. Quy tắc `/*` ở `.gitignore` gốc vẫn ẩn tệp mới trong `web/`. Khi thêm mã mới, kiểm tra bằng `git status --ignored --short -- web/` rồi dùng `git add -f -- web/ten-tep-moi` cho đúng tệp muốn chia sẻ. Xem lại `git diff --cached --name-status` trước khi commit. Để tệp CSV người dùng, cấu hình cục bộ, môi trường Python và bộ cài skill ngoài Git.

Báo cáo RF theo vùng kiểm tra SHA-256 trên từng byte của mã nguồn. Bản gốc dùng LF cho `report_by_zone.py` và CRLF cho `Chuan_bi_chung/06_Baseline_va_danh_gia/evaluation.py`. Nếu Git xuất tệp dùng chung với LF, có thể chạy `python -B Mo_hinh/04_Random_Forest/rf_v2/report_by_zone.py --output <thu_muc_moi>` và đối chiếu hai bảng CSV với bản lưu. Web đọc trực tiếp các dự báo gốc.
