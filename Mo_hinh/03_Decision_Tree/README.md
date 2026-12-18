# Decision Tree — bản R2 chung

Phương án chính là **R2 dùng F1 gốc cho cả Yellow và Green**, mỗi dataset học một cây CART riêng. Giữ bản gốc để đối chứng. Cấu hình cuối chỉ học từ tháng 1–4/2023, không ghép validation vào train.

Xem [báo cáo tổng hợp](Ket_qua_chinh/BAO_CAO_TONG_HOP.md) và [bảng điểm](Ket_qua_chinh/metrics.csv).

| Dataset | Độ sâu | Mẫu tối thiểu/lá | MAE tháng 5 | MAE tháng 6 |
|---|---:|---:|---:|---:|
| Yellow | 12 | 50 | 22.616167 | 22.985156 |
| Green | 10 | 50 | 1.939493 | 1.894822 |

R2 giữ nguyên 9 đặc trưng F1, không tạo thêm biến chênh lệch/tỷ lệ/sin-cos/trung bình. Mã hóa 10 vùng bằng one-hot tạo 18 cột cho cây. Mô hình học phần dư trên thang căn so với mức nền lag cố định, và co giá trị lá về nút cha với prior 60. Vẫn chỉ có một cây; không huấn luyện GBDT hay Forest. Chi tiết công thức nằm trong báo cáo.

**Chỉ dùng tháng 1–6/2023:** train tháng 1–4, CV bên trong train, validation tháng 5, test tháng 6. Tháng 6 đã được xem trước trong quá trình thử nghiệm; ghi rõ hạn chế này, không coi là kiểm chứng hoàn toàn độc lập.

| File/thư mục | Mục đích |
|---|---|
| `decision_tree_r2.py` | Bộ ước lượng R2 tự chứa và lệnh tái huấn luyện cấu hình cố định |
| `train_decision_tree.py` | Luồng thuật toán cơ bản theo bộ huấn luyện chung |
| `finalize_r2.py` | Tổng hợp điểm, ổn định theo tháng/vùng/giờ và biểu đồ |
| `verify_final.py`, `test_r2_final.py` | Kiểm chứng mô hình, dữ liệu dự đoán, điểm và tính độc lập từng dòng |
| `Ket_qua_chinh/models/` | Hai mô hình R2 đã khóa và hai cây gốc đối chứng |
| `Ket_qua_chinh/evidence/` | Bảng thử nghiệm/CV và bằng chứng lựa chọn chung |

Chạy từ thư mục gốc BTL:

```powershell
python -X utf8 Mo_hinh/03_Decision_Tree/verify_final.py
python -X utf8 -m unittest discover -s Mo_hinh/03_Decision_Tree -p test_r2_final.py -v
# Tái huấn luyện vào một thư mục chưa tồn tại, không ghi đè mô hình đã khóa:
python -X utf8 Mo_hinh/03_Decision_Tree/decision_tree_r2.py --output outputs/R2_tai_lap_moi
```

Lệnh tổng hợp chỉ fit lại các fold CV với cấu hình cố định để phân tích ổn định; không fit lại hai R2 cuối hoặc chọn thêm tham số. Khi nạp joblib từ chương trình khác, thêm thư mục này vào `sys.path` và truyền DataFrame 9 đặc trưng F1.

Các file thử nghiệm không còn dùng đã được lưu đầy đủ, kiểm tra CRC/SHA256 rồi xóa khỏi thư mục làm việc. Bản khôi phục: `outputs/decision_tree_backup_4d6094a3/DecisionTree_before_cleanup.zip`; danh sách và hash trong `Ket_qua_chinh/cleanup_receipt.json`. Không xóa dữ liệu dùng chung hoặc phần mô hình của thành viên khác.

Biên nhận dọn phạm vi và lượt smoke: `Ket_qua_chinh/scope_cleanup_receipt.json`.

Bản 34 cột trước đây đã được thay thế theo yêu cầu người dùng; giữ nguyên tham số, học phần dư và co giá trị lá. Lựa chọn dựa vào CV/tháng 5 trước khi chấm lại tháng 6. Bằng chứng: `Ket_qua_chinh/evidence/F1_ablation_summary.csv`. Bản sao phục hồi: `outputs/tree_f1_switch_eaec3468/previous_34_column_package.zip`.

## Kết quả trực quan để đưa lên web

Đã có [bộ tài nguyên web](Truc_quan_web/README.md): 8 biểu đồ SVG + PNG, dữ liệu KPI, bảng CSV và JSON đầy đủ dự đoán test của 10 vùng mỗi dịch vụ. Dùng SVG/PNG trực tiếp với HTML/CSS; bộ lọc tương tác cần JavaScript, dự báo mới cần backend Python.

```powershell
python -B -X utf8 Mo_hinh/03_Decision_Tree/export_web_assets.py
python -B -X utf8 Mo_hinh/03_Decision_Tree/export_web_assets.py --check
```

Lệnh này không huấn luyện lại, không chọn lại mô hình hoặc sửa gói kết quả chính. Khi tạo lại metrics/dự đoán chính, chạy lại lệnh xuất để cập nhật tài nguyên web.

## Thử thêm lịch và thời tiết

Đã thử 8 phiên bản × 2 dịch vụ × 3 fold CV và validation tháng 5, giữ nguyên siêu tham số và lõi R2. [Báo cáo đầy đủ](Ket_qua_bo_sung_dac_trung/BAO_CAO_THU_NGHIEM.md), [bảng điểm](Ket_qua_bo_sung_dac_trung/summary.csv).

Dữ liệu F2 hiện có đủ thời tiết/lịch Jan–May để thử, không cần tải thêm. Cache được trích từ Parquet đã xử lý, không được gọi là CSV nguồn gốc phục hồi. CSV nguồn thời tiết/tọa độ vẫn thiếu nên chưa xác minh được phiên bản và độ trễ công bố của thời tiết gốc.

Bản dùng thời tiết giờ trước không cải thiện rõ. Lịch ngày lễ/cao điểm giảm MAE chuẩn hóa chung khoảng 0,19% trên tháng 5 và 0,29% trên CV; lợi ích nhỏ. Giữ F1 gốc làm bản chính, không tự động thay thế hoặc chấm lại June. Hai bản dùng thời tiết giờ đích chỉ là đối chứng có điều kiện, không coi là thử nghiệm dự báo thời tiết thực tế.

Mã thử riêng: `weather_experiments.py`; kiểm thử căn giờ quá khứ, DST và hợp đồng đầu vào:

```powershell
python -B -X utf8 -m unittest discover -s Mo_hinh/03_Decision_Tree -p test_weather_experiments.py -v
```
