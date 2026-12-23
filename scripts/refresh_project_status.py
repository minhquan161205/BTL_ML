"""Refresh current landing docs after compaction without retraining/retesting models."""
from pathlib import Path
import json,hashlib
ROOT=Path(__file__).resolve().parents[1]
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 if (ROOT/'web/static/map.js').exists():
  raise SystemExit('Historical one-off compaction script: refusing to overwrite current map/runtime documentation or provenance. Use scripts/run_full_audit.py for current verification.')
 cleanup=json.loads((ROOT/'scripts/Ket_qua_tinh_gon_20261223/cleanup_receipt.json').read_text(encoding='utf8'))
 linear_path=ROOT/'runtime/linear_1_8/manifest.json';linear=json.loads(linear_path.read_text(encoding='utf8'))
 linear['source_code_sha256']={'Mo_hinh/01_Linear_Regression/linear_basis_v2.py':sha(ROOT/'Mo_hinh/01_Linear_Regression/linear_basis_v2.py')}
 linear_path.write_text(json.dumps(linear,ensure_ascii=False,indent=2),encoding='utf8')
 p=ROOT/'README.md';s=p.read_text(encoding='utf8')
 s=s.replace('Tái tạo toàn bộ trên máy mới còn phụ thuộc nguồn F2 và runtime Linear riêng.','Linear đã có bản xuất suy luận1.8; F2 đã có snapshot đầu vào để tái tạo. CSV nguồn gốc/thời điểm phát hành thời tiết vẫn cần phân biệt với snapshot.')
 s=s.replace('`setup.cmd` còn chuẩn bị profile Linear bằng Python 3.13, nên có thể báo thiếu phần Linear dù web đã sẵn sàng.','`setup.cmd` mặc định chuẩn bị web/core1.8, dùng được cả bản xuất Linear. Profile1.7/Python3.13 chỉ tùy chọn qua `setup.cmd --profile linear` khi cần nạp checkpoint gốc.')
 s=s.replace('RF/Ridge/Tree dùng sklearn1.8.0. Linear V2 cần sklearn1.7.0 trong `.venv-linear`; chỉ sẵn sàng khi replay May/June đạt. Không sửa pickle để bỏ lỗi phiên bản.','RF/Ridge/Tree và bản xuất Linear trong runtime/linear_1_8 đều dùng sklearn1.8.0. Bản xuất Linear đã khớp29.280 dự báo, sai khác tối đa1.14e-13, không fit lại và không thay checkpoint gốc. Bản gốc1.7 còn nguyên và chỉ cần profile cũ nếu muốn dùng nguyên bản. Xem [runtime/README.md](runtime/README.md).')
 s=s.replace('F2 còn cần hai CSV gốc `nyc_taxi_zone_coordinates.csv`, `nyc_zone_weather_2023.csv`, hiện chưa có trên máy này. Parquet F2 và kết quả mô hình vẫn đầy đủ; không tạo nguồn giả để thay CSV thiếu.','F2 đã tái tạo được bằng snapshot Nguon_F2/weather_snapshot.parquet, trích đúng số liệu từ features_all_v2 đã có. Hai CSV gốc vẫn chưa phục hồi; snapshot không được gắn nhãn là nguồn gốc hoặc forecast biết trước. Xem [Nguon_F2/README.md](Chuan_bi_chung/04_Tao_dac_trung/Nguon_F2/README.md).')
 s += '\n## Tinh gọn và chuẩn bị map\n\nĐã dọn '+str(cleanup['MiB_removed'])+' MiB file dư; giữ các mô hình chính, bảng so sánh và checkpoints thí nghiệm được chọn. Weights08 không được chọn đã xóa có biên nhận; full replay mọi ứng viên cần tái tạo theo công thức cũ.\n\nĐã có GeoJSON candidate khớp20/20 vùng. Chưa xây giao diện map. Xem [Kế hoạch map](web/map_resources/KE_HOACH_MAP.md). Phần kiểm chứng ngoài mẫu/browser được hoãn theo yêu cầu.\n'
 p.write_text(s,encoding='utf8')
 p=ROOT/'scripts/ENVIRONMENTS.md';p.write_text('''# Môi trường hiện tại

Mặc định setup.cmd chuẩn bị `.venv-web`, Python3.14 và sklearn1.8.0 theo scripts/environments/web.txt. Web, Ridge, Tree, RF và **bản xuất Linear1.8** cùng dùng profile này. Không thay thư viện Python toàn máy.

Linear gốc được tạo bằng sklearn1.7.0 và vẫn giữ nguyên. Hai bản xuất trong runtime/linear_1_8 dựng lại đối tượng spline native từ knots/hệ số đã học, không fit; đã nạp lại nghiêm ngặt và khớp29.280 dự báo May/June, sai khác tối đa1.14e-13. Manifest ghi nguồn và cảnh báo khi nhập bản cũ. Không gọi checkpoint gốc1.7 là tương thích native1.8.

```powershell
setup.cmd
start.cmd
run_model.cmd core runtime/linear.py --service yellow --input Chuan_bi_chung/05_Chia_tap_va_tien_xu_ly/Ket_qua_v2/Yellow/03_Test/yellow_test.parquet --output outputs/linear_predictions.csv
```

Nếu cần dùng đúng checkpoint gốc1.7, cài Python3.13 và chạy `setup.cmd --profile linear`, rồi `run_model.cmd linear scripts/verify_linear_runtime.py`. Đây là profile legacy tùy chọn; venv cài dở đã xóa khi tinh gọn. `--profile all` vẫn yêu cầu cả hai. Không bỏ qua cảnh báo phiên bản để ghi PASS.

Web xem kết quả không cần Torch. Suy luận RF–Chronos/đa bước dùng Python3.14 với requirements09/10 và weights trong outputs/pretrained. Thư viện/weights hiện có trên máy này; khi chuyển máy cần cài/tải theo manifest07. Chưa tạo môi trường suy luận mới chỉ để chuẩn bị map; tải model một lần và chia sẻ giữa hai dịch vụ khi triển khai.

Việc chuyển runtime và dựng lại snapshot chỉ là đối chiếu chức năng cần thiết cho sửa lỗi. Chưa chạy thêm holdout/browser hoặc đánh giá tổng quát hóa trong lượt tinh gọn.
''',encoding='utf8')
 p=ROOT/'RA_SOAT_HE_THONG.md';p.write_text(f'''# Trạng thái sau tinh gọn — 23/12/2026

## Đã hoàn tất

| Hạng mục | Kết quả |
|---|---|
| Tinh gọn | Xóa{cleanup['files_removed']} file dư, giải phóng{cleanup['MiB_removed']} MiB, có danh sách và SHA |
| Mô hình chính | Giữ nguyên bốn thư mục thành viên, baseline/cơ bản,50/50 và mô hình đa bước; không thay điểm/chạy train lại |
| Kho thử nghiệm | Giữ bảng điểm/predictions/CV và checkpoint08 đã chọn cho so June, hai seed; xóa weights/trace ứng viên không được chọn |
| Linear | Có hai bản xuất native1.8 trong runtime/linear_1_8, khớp29.280 dự báo đã lưu; bản gốc1.7 giữ nguyên |
| F2 | Snapshot sáu biến thời tiết86.860 dòng/20 vùng; dựng lại4 bảng all/ready có170.360 dòng khớp giá trị, atol1e-12; không tạo CSV giả |
| Map | GeoJSON candidate khớp20/20 vùng; có preview và kế hoạch. Chưa xây UI/endpoint map |

## Những điểm vẫn phải hiểu đúng

- CSV nguồn gốc F2 chưa phục hồi; snapshot chỉ tái lập đúng đầu vào đã lưu, không chứng minh forecast thời tiết đã có tại origin. Bảng tối ưu Linear/Ridge là đối chiếu lịch sử có điều kiện. Map mặc định RF–Chronos/Chronos không dùng F2.
- Profile Linear gốc1.7 chưa được cài, nhưng không còn chặn suy luận vì đã có bản xuất1.8. Bản xuất không phải huấn luyện hoặc thay đổi thuật toán.
- June đã được xem trước; chưa loại trừ trùng dữ liệu với nguồn pretraining Chronos. Kiểm chứng ngoài mẫu, browser và topology map đầy đủ để sau theo yêu cầu.
- GeoJSON khảo sát là bản TLC chuyển đổi qua mirror công khai. Tải ZIP trực tiếp từTLC bị chặn bởi kết nối/DNS; trước phát hành cần đối chiếu nguồn chính thức và attribution. Đã kiểm tra ID và phạm vi tọa độ cho20 vùng, chưa kiểm định topology toàn diện.
- Điều phối/CSV của web cũ vẫn RF V2. Adapter50/50 và đa bước đã có nhưng chưa được nối vào map.

## Hồ sơ

Biên nhận: scripts/Ket_qua_tinh_gon_20261223/cleanup_receipt.json và archived_checkpoint_pruning.json. Runtime: runtime/README.md. Nguồn F2: Chuan_bi_chung/04_Tao_dac_trung/Nguon_F2. Map: [KE_HOACH_MAP.md](web/map_resources/KE_HOACH_MAP.md).

Báo cáo kiểm tra trước tinh gọn nằm ở scripts/Ket_qua_ra_soat_20261223, mô tả trạng thái tại thời điểm kiểm tra; sau xóa weights phụ, không dùng receipt cũ để tuyên bố còn đủ mọi checkpoint thử nghiệm. Các bảng dự báo so sánh vẫn giữ.

Chỉ sử dụng Jan–June2023. July1 là cận trên không bao gồm. Không commit/push. Không thực hiện thêm đánh giá holdout/browser trong lượt này.
''',encoding='utf8')
 p=ROOT/'web/README.md';s=p.read_text(encoding='utf8');s += '\n## Cập nhật sau tinh gọn\n\nLinear có bản xuất1.8 chung runtime/core, không cần1.7 để dùng bản xuất. F2 có snapshot tái tạo nhưng giả định thời tiết vẫn giữ. Đã bỏ ảnh sao chép không được gallery tham chiếu. Tài liệu web trước sửa là hồ sơ lịch sử trong biên nhận cũ; ZIP backup dư đã dọn. Tài nguyên map chỉ chuẩn bị tại map_resources; chưa có tab map. Xem map_resources/KE_HOACH_MAP.md.\n';p.write_text(s,encoding='utf8')
 p=ROOT/'Mo_hinh/10_Advanced_Upgrade/Ket_qua_20261223/final/KET_QUA_TONG_HOP.md';s=p.read_text(encoding='utf8');s += '\n## Cập nhật sau tinh gọn\n\nSố liệu giữ nguyên. Linear có bản xuất native1.8 khớp29.280 dự báo, không fit lại; F2 đã tái tạo được từ snapshot đầu vào đã lưu. CSV gốc và tính khả dụng thời tiết vẫn chưa được chứng minh. Weights08 không được chọn đã dọn, mọi bảng đối chứng và checkpoint được chọn còn giữ. Map mới ở mức dữ liệu/kế hoạch, phần kiểm chứng mới để sau.\n';p.write_text(s,encoding='utf8')
 print('Current documentation refreshed; no model fit or new quality evaluation')
if __name__=='__main__':main()
