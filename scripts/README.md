# Kiểm tra kết quả trước khi push

Thành viên cần pull bản `.gitignore` mới trước khi thêm kết quả.

Lưu kết quả trong thư mục mô hình tương ứng dưới `Mo_hinh/`, hoặc đầu ra
chuẩn bị chung dưới `Chuan_bi_chung/`. Các thư mục này cho phép bảng CSV,
JSON, Parquet, checkpoint Joblib/Pickle, biểu đồ PNG/SVG, trang HTML,
báo cáo PDF/Word/PowerPoint, log và tệp SHA256, kể cả khi đổi tên thư mục kết quả.

Chạy tại thư mục gốc dự án:

```powershell
python -B scripts/check_push_results.py
```

Lệnh kiểm tra các tệp hiện có, quy tắc ignore đang có hiệu lực trên máy và
kích thước tệp. `PASS` nghĩa là không phát hiện kết quả bị loại nhầm hoặc
tệp vượt 100 MiB; lệnh cũng liệt kê tệp lớn hơn 50 MiB để kiểm tra.
Lệnh không stage, commit hoặc push; không kiểm tra quyền truy cập remote.

Sau khi kiểm tra, xem `git status --short`, thêm những tệp cần bàn giao,
commit và push như bình thường. Các tệp mới hiện `??` cần được `git add`
thì mới có trong commit.

Raw trong `data_yellow/`, `data_green/`, bản lưu trong `outputs/`, cache,
môi trường Python, `.env`, ZIP, tệp tạm, quarantine và thư mục
`Thu_chay*`/`Thu_nghiem_mot_cay` vẫn được bỏ qua. Không đặt kết quả cuối
trong các thư mục này. Tài liệu môn học ở gốc dự án vẫn nằm ngoài danh sách
đưa lên Git; đặt báo cáo mô hình trong thư mục mô hình của thành viên.
