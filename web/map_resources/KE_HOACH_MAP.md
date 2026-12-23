# Ứng dụng map — trạng thái triển khai

Đã tích hợp thành tab **Bản đồ** trong TaxiScope. Chạy start.cmd và chọn tab; hướng dẫn đầy đủ tại [web/README.md](../README.md).

| Hạng mục | Hiện trạng |
|---|---|
| Nền bản đồ | SVG vector local + nền đường phố OpenStreetMap theo viewport, chiếu Web Mercator đúng tỷ lệ,263 feature NYC; không cần API key |
| Phạm vi |10 vùng Yellow,10 vùng Green; ghép zone_id, không ghép tên |
| Thời gian |May–June2023; ngày cuối tháng tối đa18:00, không sang tháng7 |
| Chạy dự báo |Worker CPU bất đồng bộ, dùng lịch sử Jan1 đến origin−1; không fit; chia sẻ Chronos |
| Chính sách |h1 RF–Chronos50/50; h2–h6 Chronos direct6; UI chọn1/3/6 |
| Khoảng dự báo |90% đích1 từ ledger lịch sử; không áp dụng cho3/6 |
| Xem lại |Chế độ riêng đọc predictions đã chốt, có actual để đối chiếu |
| Trực quan |Bố cục theo ảnh mẫu: vùng vàng–cam, popup navy, chi tiết/dự báo-thực tế, đồ thị theo ngày, xếp hạng, zoom/pan/fit, CSV |
| Kiểm tra |Unit/component/HTTP; suy luận thật cả hai dịch vụ và cache; xem inference_verification.json |
| Còn giới hạn |Chưa browser QA qua MCP Playwright; chưa đối chiếu ZIP gốc/topology; không có dữ liệu taxi trực tiếp |

Nguồn hình học và SHA tại manifest.json. city_zones.geojson chứa263 feature nhưng260 ID khác nhau (một số ID lặp ở nền);20 vùng dự báo đều khớp duy nhất. selected_zones_candidate.geojson và preview là tài nguyên khảo sát ban đầu, không được dùng để hiển thị giá trị dự báo giả.

API: GET /map/meta, /map/geometry, /map/day?service=…&date=…&horizon=…, /map/saved?service=…&origin=…; POST /map/forecast JSON; GET /map/jobs/{id}. Job giới hạn hàng chờ, cache theo dữ liệu/mô hình/origin, thiếu hoặc trùng giờ/vùng bị từ chối. Mô hình đã chốt và các kết quả đánh giá không thay đổi.
