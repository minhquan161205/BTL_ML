# TaxiScope — web kết quả

Bốn tab: Tổng quan, So sánh, Điều phối, Bản đồ. Ba tab cũ giữ luồng hiện tại; Bản đồ thêm chạy mô hình từ lịch sử hoặc xem dự báo đã lưu. Không huấn luyện lại khi bấm chạy, không thu thập taxi trực tiếp.

## Chạy

Nhấp start.cmd ở gốc repo. Môi trường web: `.venv-web`, Python3.14, sklearn1.8.0. Cài riêng bằng `py -3.14 scripts/setup_environments.py --profile web`; không cần Chronos để chỉ xem kết quả.

Lệnh thủ công: `.venv-web/Scripts/python.exe -B -X utf8 web/server.py`. Mở http://127.0.0.1:8765; thêm `--port 8766` nếu cần, dừng Ctrl+C. Không dùng file://. Xem [ENVIRONMENTS.md](../scripts/ENVIRONMENTS.md).

## Phạm vi

| Màn hình | Nội dung |
|---|---|
| Tổng quan | Linear, Ridge, Tree, RF, RF–Chronos50/50; chọn mô hình để đổi đồ thị, heatmap, bảng vùng, CSV |
| So sánh cơ bản | Bốn mô hình cùng F1 trên tháng5 |
| So sánh tối ưu | Bốn mô hình tối ưu, 50/50, baseline; tháng5/6, cả tháng và10 vùng |
| Mục nâng cấp thu gọn | Chronos đa bước; bảng giờ1/3/6; khoảng80%/90% một giờ, đồ thị90% và CSV theo vùng/ngày |
| Điều phối | Luồng cũ RF V2; CSV chạy RF một giờ |
| Bản đồ | Ranh giới NYC offline; Yellow/Green10 vùng; dự báo1/3/6 giờ, chi tiết vùng, lịch sử24h, khoảng90% đích1, CSV |

Có28 hình so sánh và7 hình nâng cấp. Ảnh phải khớp model/dataset/tháng/phiên bản; không trộn Linear refit T1–T5 vào bảng T1–T4. Khoảng một giờ không dùng cho đích3/6 giờ.

`comparison-data.js` chứa kết quả mô hình chính; `upgrades-data.js` chứa kết quả nâng cấp. data.py/API lịch sử và forecast.py/CSV vẫn chỉ RF. server.py phục vụ tài nguyên cục bộ; tài nguyên thiếu trả404. Khi cập nhật Linear, dùng `run_model.cmd core scripts/update_linear_web_results.py`, rồi tạo lại hình bằng scripts/build_comparison_figures.py. Không sửa điểm thủ công.

## Giới hạn

Linear/Ridge F2 dùng thời tiết và lượng mưa lịch sử tổng hợp của giờ đích theo xác nhận của nhóm; kết quả là đánh giá hồi cứu có sử dụng thời tiết thực tế, không phải đầu vào dự báo thời tiết. June đã được xem trong phát triển; chưa loại trừ trùng nguồn pretraining Chronos. Bảng đa bước có7.150 mẫu/đích June; bảng một giờ7.200. Độ phủ khoảng dự báo đo trên toàn tháng, không phải bảo đảm cho từng vùng/giờ. Chuỗi web/CSV làm tròn sáu chữ số.

## Kiểm tra

```powershell
.\.venv-web\Scripts\python.exe -B -X utf8 -m unittest discover -s web -p "test_*.py" -v
node web/test_comparison.cjs
node web/test_upgrades.cjs
.\.venv-web\Scripts\python.exe -B -X utf8 web/verify_http_upgrades.py
```

Lượt rà soát hiện tại dùng Python, component Node và HTTP thật; chưa kiểm thử layout/accessibility bằng trình duyệt thật. test_browser.cjs là bộ test tùy chọn có sẵn, không phải bằng chứng đã chạy trên bản web hiện tại. Những tuyên bố Edge/responsive của bản bàn giao cũ không thay thế kiểm tra bản mới.

Git hiện cho phép web, không cần git add -f. Kiểm tra bằng scripts/check_push_results.py. Các bản sao tài liệu trước sửa đã dọn; giữ báo cáo kiểm tra cuối tại scripts/Ket_qua_kiem_tra_toan_bo_20261223.

## Cập nhật sau tinh gọn

Linear có bản xuất1.8 chung runtime/core, không cần1.7 để dùng bản xuất. F2 có snapshot tái tạo; dữ liệu thời tiết được xác nhận là lịch sử tổng hợp, giữ nguyên để đánh giá hồi cứu. Đã bỏ ảnh sao chép không được gallery tham chiếu. Tài liệu web trước sửa là hồ sơ lịch sử trong biên nhận cũ; ZIP backup dư đã dọn. Tab Bản đồ dùng ranh giới local tại map_resources và nền đường phố OpenStreetMap trực tuyến; không cần API key. Mất mạng vẫn hiển thị ranh giới. Xem map_resources/KE_HOACH_MAP.md.


## Dùng tab Bản đồ

1. Nhấp start.cmd, chọn **Bản đồ** trên thanh điều hướng.
2. Chọn Yellow/Green, ngày tháng5–6/2023 và thời điểm chạy theo New York.
3. Mặc định mở **Kết quả đã lưu**, tự hiển thị dữ liệu thật để trình diễn, không cần Torch. Đổi sang **Chạy mô hình từ lịch sử** và bấm **Chạy dự báo** khi cần suy luận mới.
4. Chọn đích1/3/6 giờ; bấm vùng hoặc tên trong danh sách. Cột phải có dự báo/thực tế, đồ thị theo ngày và xếp hạng. Xuất CSV lấy10 vùng của đích đang chọn.

Lịch sử dừng trước giờ chạy. Chạy lúc18:00 có đích1 là18:00–19:00, đích3 là20:00–21:00, đích6 là23:00–00:00. Đây là số lượt trong một giờ đích, không phải tổng nhiều giờ. Ngày cuối tháng chỉ chọn tới18:00; không dùng tháng7. Vùng xám nằm ngoài phạm vi mô hình; vùng chưa chạy có trạng thái riêng.

Suy luận thật: h1 RF–Chronos50/50; h2–h6 Chronos direct6. Khoảng90% chỉ ở h1 khi có ledger lịch sử tương ứng. Mặc định inference không gửi actual tại giờ đích về giao diện. Chế độ đã lưu có actual và ghi rõ nguồn.

Worker CPU được tải khi cần và chia sẻ Chronos giữa hai dịch vụ. Máy hiện tại đã có đủ thư viện/weights; cold start khoảng26–29 giây, Green tiếp theo khoảng3 giây ở mốc kiểm tra June2 18:00. Thời gian phụ thuộc máy/ngày; giới hạn worker120 giây, tối đa6 job đợi/chạy. Kết quả được cache ở outputs/map_cache theo phiên bản mô hình, snapshot lịch sử, dịch vụ, origin; đổi bộ lọc không giữ dự báo của phạm vi cũ.

Máy khác: ngoài profile web, cần Python suy luận có Torch/Chronos và các dependency trong Mo_hinh/09_RF_Chronos_Validation/requirements_verified.txt và Mo_hinh/10_Advanced_Upgrade/requirements_verified.txt; weights theo manifest07. Mặc định worker dùng Python nền của venv web; có thể đặt TAXI_INFERENCE_PYTHON thành đường dẫn Python suy luận riêng trước khi chạy start.cmd. Không cài Torch vào web chỉ để xem dữ liệu lưu. Lỗi runtime được báo rõ, không tự đổi sang chế độ lưu để giả chạy mô hình. Log: outputs/map_runtime/worker.log.

Kiểm tra map: `node web/test_map.cjs`; unittest trên bao gồm test_map.py. Chạy ` .venv-web/Scripts/python.exe -B -X utf8 web/verify_map_inference.py` để kiểm tra thực qua HTTP, cache, không trả nhãn tương lai và đối chiếu hai dịch vụ; không fit. Biên nhận: map_resources/inference_verification.json. Ranh giới263 feature từ bản chuyển đổi TLC qua mirror, khớp20/20 vùng; chưa xác nhận trực tiếp ZIP gốc hay topology toàn diện. Chưa kiểm tra layout/drag/zoom bằng browser thật vì MCP Playwright không có trong phiên triển khai.


## Sửa giao diện theo ảnh mẫu và rà soát web

Bản đồ dùng bố cục rộng khoảng2/3 bên trái, một bảng trắng bên phải; màu nước xanh nhạt, vùng vàng–cam, vùng đang chọn viền navy. Số dự báo trên vùng, popup, chú giải gradient và cặp thẻ dự báo/thực tế dùng số liệu thật; không sao chép số minh họa hay kéo giãn ranh giới để giống hình phác thảo. Ngày mặc định15/06/2023,17:00, xem kết quả đã lưu. Mô hình hiển thị đúng chính sách h1/h3/h6, không giả bộ cho chọn mô hình chưa được nối.

Nền đường phố là các tile OpenStreetMap theo viewport hiện tại, browser tự cache theo HTTP; không tải hàng loạt/prefetch. Ghi nguồn luôn hiện ở góc bản đồ. Mất mạng dùng ranh giới vector offline. Khi triển khai cần Internet để hiện đường phố. CSP chỉ mở nguồn ảnh tile.openstreetmap.org, không mở script bên ngoài.

GET /map/day?service=yellow&date=2023-06-15&horizon=1 cung cấp biểu đồ theo24 giờ đích ở chế độ đã lưu. Khóa ghép là thời gian đích và zone_id; h3/h6 được dịch đúng từ origin, thiếu dự báo hiển thị gap. Chế độ inference không gọi endpoint này; biểu đồ gồm18 giờ đã quan sát và6 giờ dự báo, không trả actual tương lai.

Lỗi Tổng quan đã sửa: prepare() nay tổng hợp chuỗi ngày/giờ và xếp hạng vùng trước khi vẽ. Thẻ MAE trước đây vẫn có dữ liệu nhưng series/ranks bị rỗng. Kiểm tra cả5 mô hình, hai dịch vụ, hai tháng, bộ lọc ngày/vùng, MAE, baseline, điều khiển bàn phím, CSV; kiểm tra Điều phối gồm phân bổ xe, thông số không hợp lệ, luồng CSV và chuyển tab. Lệnh bổ sung: `node web/test_dashboard.cjs`. Chưa có kiểm tra layout/tiles/drag trên browser thật vì không có MCP Playwright.


## Kiểm tra browser thực

Đã kiểm tra trực tiếp cả4 tab, desktop1440px và mobile390px, biểu đồ Tổng quan, modal/CSV so sánh, form Điều phối và CSV mẫu RF, map archived/inference, zoom/pan/chọn vùng và biên June30. Không ghi nhận lỗi console trong các luồng này. Biên nhận browser_verification.json có hash mã nguồn để phân biệt với các ghi chú "chưa browser QA" của các đợt trước. Công cụ dùng là browser CUA được người dùng cho phép thay cho MCP Playwright không sẵn có. Đây là kiểm tra các luồng nêu trong biên nhận, không phải cam kết mọi thiết bị/đầu vào đều đã kiểm hết.
