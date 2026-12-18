# So sánh bốn thuật toán cơ bản

Cùng F1 gốc 9 đặc trưng, cùng 27.110 mẫu train tháng 1–4 và 7.440 mẫu validation tháng 5 cho mỗi dịch vụ. Dùng chung tiền xử lý và cách tính MAE/RMSE. Không dùng kết quả các bản mở rộng hoặc test tháng 6 trong biểu đồ này.

“Cơ bản” là giữ thuật toán gốc, có chọn tham số theo CV; không có nghĩa mọi tham số đều là mặc định của thư viện.

| Thuật toán | Cấu hình |
|---|---|
| Linear Regression | sklearn LinearRegression, OLS, không tương tác hoặc biến đổi nhãn |
| Ridge | F1/base, alpha Yellow 30 và Green 150 từ bảng CV đã công bố; không dùng bốn checkpoint interaction hiện có |
| Decision Tree | Hai checkpoint CART gốc đã lưu; không dùng R2, học phần dư hoặc co lá |
| Random Forest | V1 trên F1 cho cả hai dịch vụ; chọn lại trong grid V1 bằng ba fold thời gian trong train, không dùng RF V2 hoặc chọn Green F0 |

![So sánh bốn mô hình cơ bản](Ket_qua/so_sanh_4_mo_hinh_co_ban.svg)

- `Ket_qua/so_sanh_4_mo_hinh_co_ban.svg`: ảnh co giãn để đưa lên HTML/CSS.
- `Ket_qua/so_sanh_4_mo_hinh_co_ban.png`: ảnh dự phòng, dùng báo cáo/slide.
- `Ket_qua/comparison.csv`, `comparison.json`: số liệu đầy đủ để dựng bảng/biểu đồ trên web.
- `Ket_qua/predictions/`: đủ dự đoán, nhãn và khóa validation của tám tổ hợp mô hình/dịch vụ.
- `Ket_qua/*_forest_cv.csv`: kết quả CV lựa chọn RF V1 trên F1.
- `Ket_qua/protocol.json`, `manifest.json`: cấu hình thực tế, xuất xứ, hash và bằng chứng kiểm chứng.

Biểu đồ có thang riêng cho Yellow và Green. Đường đứt là baseline lag_168, không phải mô hình thứ năm. Sai số càng thấp càng tốt. Đây là so sánh validation để mô tả các bản cơ bản; không phải bảng test cuối và không dùng để đổi mô hình đã chốt.

Tạo bộ kết quả lần đầu:

```powershell
python -B -X utf8 Mo_hinh/So_sanh_co_ban/compare_basic_models.py
```

Script không ghi đè thư mục kết quả đã có. Muốn vẽ lại từ số liệu đã kiểm chứng:

```powershell
python -B -X utf8 Mo_hinh/So_sanh_co_ban/compare_basic_models.py --plot-only
```

Lần so sánh này không thay checkpoint chính của bốn thành viên và không tạo bảng test tháng 6 mới.
