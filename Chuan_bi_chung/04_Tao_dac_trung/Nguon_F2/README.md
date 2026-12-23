# Đầu vào F2 được khôi phục

weather_snapshot.parquet giữ đúng sáu cột thời tiết theo zone_id và target_hour_utc đã tồn tại trong hai bảng features_all_v2 của các thành viên:20 vùng ×4.343 giờ =86.860 dòng. Không chứa nhãn taxi. Manifest lưu SHA nguồn, SHA snapshot và thông tin hai CSV gốc hiện còn thiếu.

Đây là **snapshot suy ra từ đặc trưng đã lưu**, không tự nhận đã tải lại hoặc khôi phục byte của CSV gốc. Tọa độ không nằm trong21 đầu vào F2 nên không cần tạo tọa độ giả để dựng lại đặc trưng. Khi hai CSV gốc đều có, builder vẫn ưu tiên nhánh gốc và kiểm tra tọa độ như trước.

Builder mặc định tự nhận snapshot nếu thiếu CSV:

```powershell
python Chuan_bi_chung/04_Tao_dac_trung/build_features_v2.py --output outputs/f2_rebuild
```

Lượt dựng lại đã so cùng giá trị/khóa của cả features_all/ready Yellow và Green,170.360 dòng bảng, sai số số học không quá1e-12; storage dtype categorical có thể khác. Đầu ra gốc chưa bị ghi đè. Chi tiết rebuild_receipt.json.

Nhóm đã xác nhận thời tiết và lượng mưa là dữ liệu lịch sử tổng hợp của giờ đích, không phải forecast/nowcast. Giữ nguyên F2 và kết quả để đánh giá hồi cứu có sử dụng thời tiết thực tế. Snapshot không biến dữ liệu này thành dự báo thời tiết phát hành trước origin. Map giai đoạn đầu dùng RF–Chronos/Chronos, không phụ thuộc F2.
