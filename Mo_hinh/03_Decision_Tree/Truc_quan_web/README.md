# Bộ trực quan Decision Tree R2 cho web

Nguồn duy nhất: ../Ket_qua_chinh, bản F1 gốc 9 đặc trưng (18 cột sau one-hot vùng). Bộ này chỉ xuất lại kết quả; không fit hoặc tối ưu mô hình.

## Sử dụng

- figures/: 8 biểu đồ, mỗi biểu đồ có SVG sắc nét khi co giãn và PNG dự phòng. Dùng đường dẫn tương đối khi đưa vào website.
- data/dashboard.json: thông số, điểm validation/test, mức cải thiện để làm thẻ KPI.
- data/yellow_predictions.json và green_predictions.json: đầy đủ 720 giờ × 10 vùng tháng 6; thời gian có UTC offset New York, mảng thực tế/dự đoán/sai số theo vùng.
- data/*.csv: bảng điểm, sai số theo vùng/giờ và dự đoán để tải xuống.
- data/feature_importance.json: mức quan trọng MDI gộp về 9 đặc trưng gốc; không phải quan hệ nhân quả.
- web_manifest.json: nguồn, hash tệp và kết quả kiểm chứng.

HTML/CSS có thể hiển thị các ảnh SVG/PNG và số liệu tĩnh. Bộ lọc vùng/ngày hoặc biểu đồ tương tác cần thêm JavaScript. Muốn dự báo mới từ checkpoint Python cần backend; việc hiển thị kết quả đã có không yêu cầu backend.

```html
<img src="figures/01_so_sanh_test.svg" alt="So sánh MAE và RMSE tháng 6" class="chart">
```

```css
.chart { display: block; width: 100%; height: auto; }
```

## Quy ước để trình bày đúng

MAE/RMSE càng thấp càng tốt, đơn vị lượt đón trên một mẫu vùng–giờ. Tách hai dataset khi so thang sai số. Dùng tháng 6 cho thẻ kết quả test, ghi rõ test đã từng được xem.

Biểu đồ 02 cố định tuần đầu tháng 6 và vùng đứng đầu danh sách chọn tháng 1 (Yellow 132, Green 74), không chọn đoạn dự đoán đẹp. Biểu đồ 03 là tổng các dự đoán từng giờ với lịch sử cập nhật, không phải dự báo một lần cả tháng từ đầu kỳ. Biểu đồ 04–05 dùng đủ 7.200 mẫu/dataset. Biểu đồ 08 chỉ vẽ hai tầng đầu và value thuộc thang phần dư đã biến đổi, không phải số lượt đón.

Các thẻ KPI, bảng và biểu đồ nên được dựng trực tiếp từ dữ liệu kèm theo; không nhập lại số làm tròn bằng tay.

Chạy từ gốc BTL:

```powershell
python -B -X utf8 Mo_hinh/03_Decision_Tree/export_web_assets.py
python -B -X utf8 Mo_hinh/03_Decision_Tree/export_web_assets.py --check
```

Đây là bộ tài nguyên kết quả cho web, chưa phải website hoặc dịch vụ dự báo trực tiếp.
