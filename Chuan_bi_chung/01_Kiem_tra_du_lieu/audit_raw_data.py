"""BƯỚC 1: KIỂM TRA DỮ LIỆU GỐC (chỉ đọc, không làm sạch).

Mục tiêu: biết dữ liệu có đủ cột, bị thiếu ở đâu, có lệch thời gian hoặc mã vùng
bất thường không trước khi quyết định xử lý. Mỗi dòng gốc là MỘT CHUYẾN XE.
Chương trình lần lượt đọc Yellow/Green tháng 1–6/2023, mỗi lô 150.000 dòng,
để không phải đưa gần 20 triệu dòng vào RAM cùng lúc.

Chạy từ thư mục dự án:
    python Chuan_bi_chung/01_Kiem_tra_du_lieu/audit_raw_data.py
Thư viện: pandas (bảng dữ liệu), pyarrow (đọc Parquet và tính theo cột).
Xem phần TỔNG KẾT ở cuối file để biết các tệp đầu vào/đầu ra và bước sử dụng.
"""
# Path xử lý đường dẫn; argparse nhận tùy chọn dòng lệnh; json lưu cấu hình.
# platform và datetime ghi môi trường/thời điểm chạy để đối chiếu về sau.
from pathlib import Path
import argparse
import json
import platform
from datetime import datetime, timezone
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


def audit(root, output):
    # Không cho ghi báo cáo vào trong hoặc đè lên thư mục dữ liệu gốc.
    root, output = Path(root).resolve(), Path(output).resolve()
    for service in ('yellow', 'green'):
        raw = (root / f'data_{service}').resolve()
        if output == raw or output.is_relative_to(raw) or raw.is_relative_to(output):
            raise ValueError('Output must not overlap raw data directories')
    # root: thư mục dự án chứa data_yellow/data_green; output: thư mục nhận kết quả.
    # mkdir tạo cả thư mục cha khi cần, không báo lỗi nếu thư mục đã có.
    output.mkdir(parents=True, exist_ok=True)
    # Năm danh sách nhận thống kê theo file, theo cột, theo vùng, theo giờ và lỗi đọc.
    summaries, columns, zones, hours, issues = [], [], [], [], []
    # Khoảng nửa kín [01/01, 01/07): bao gồm hết tháng 6, không gồm tháng 7.
    start_all, end_all = pd.Timestamp('2023-01-01'), pd.Timestamp('2023-07-01')
    for service in ('yellow', 'green'):
        # Hai bộ đặt tên cột thời gian khác nhau, nên chọn tiền tố tương ứng.
        prefix = 'tpep' if service == 'yellow' else 'lpep'
        pickup, dropoff = prefix + '_pickup_datetime', prefix + '_dropoff_datetime'
        for month in range(1, 7):
            path = root / f'data_{service}' / f'{service}_tripdata_2023-{month:02}.parquet'
            # Thiếu file: ghi lỗi và chuyển file kế tiếp; cuối cùng phải xem read_errors/manifest.
            # Không có lỗi cú pháp chương trình không đồng nghĩa tất cả file đã đọc thành công.
            if not path.is_file():
                issues.append({'file': str(path), 'error': 'missing file'})
                continue
            try:
                # Mở cấu trúc file trước; hai cột bắt buộc là giờ đón và vùng đón.
                # Cột giờ trả chỉ để kiểm tra bổ sung, không phải đầu vào dự báo lượt đón.
                pf = pq.ParquetFile(path)
                names = pf.schema_arrow.names
                required = (pickup, 'PULocationID')
                if not all(n in names for n in required):
                    raise ValueError('Required columns absent')
                start = pd.Timestamp(2023, month, 1)
                end = start + pd.offsets.MonthBegin(1)
                # Bộ đếm tích lũy qua các lô. Một dòng có thể thuộc nhiều nhóm vấn đề,
                # nên không cộng các bộ đếm lỗi để suy ra số dòng cần loại.
                counts = dict(rows=0, pickup_missing=0, pickup_outside_file_month=0,
                              pickup_outside_project_period=0, pickup_zone_missing=0,
                              pickup_zone_invalid=0, pickup_zone_unknown_264_265=0,
                              dropoff_missing=0, dropoff_before_pickup=0,
                              trip_duration_over_24h=0, nonexistent_local_hour=0,
                              valid_time_zone_in_month=0)
                nulls = {n: 0 for n in names}
                nonfinite = {n: 0 for n in names}
                negative = {n: 0 for n in names}
                zone_counts, hour_counts = {}, {}
                earliest, latest = None, None
                # Đọc lần lượt các lô; không tải cả 12 file cùng lúc.
                for batch in pf.iter_batches(batch_size=150_000):
                    counts['rows'] += batch.num_rows
                    # Với mọi cột: đếm null; với số thực: kiểm tra NaN/vô cực; với số: đếm âm.
                    # fill_null(..., False) không tính null lần nữa là lỗi số học.
                    # pc.sum trả scalar Arrow; as_py() đổi về kiểu Python; or 0 xử lý tổng rỗng.
                    # Giá trị âm ở cột tiền có thể là điều chỉnh, chưa tự kết luận phải xóa.
                    for n, arr in zip(names, batch.columns):
                        nulls[n] += arr.null_count
                        if pa.types.is_floating(arr.type):
                            nonfinite[n] += pc.sum(pc.fill_null(pc.invert(pc.is_finite(arr)), False)).as_py() or 0
                        if pa.types.is_integer(arr.type) or pa.types.is_floating(arr.type):
                            negative[n] += pc.sum(pc.fill_null(pc.less(arr, 0), False)).as_py() or 0
                    # Chỉ đổi các cột thời gian/vùng sang pandas để giảm bộ nhớ.
                    # Các cột khác vẫn đã được kiểm tra null/số bằng Arrow ở trên.
                    use = [pickup, 'PULocationID'] + ([dropoff] if dropoff in names else [])
                    df = pa.Table.from_batches([batch]).select(use).to_pandas()
                    # t là thời gian đón; z là mã vùng. coerce đổi giá trị không đọc được thành NaT.
                    # ge/lt là >= và <; '&' là điều kiện đồng thời; '~' là phủ định mặt nạ.
                    t = pd.to_datetime(df[pickup], errors='coerce')
                    # Ép kiểu riêng cho kiểm tra; chuỗi không đổi được thành số là mã lỗi,
                    # không bị nhầm với null thật trong dữ liệu gốc.
                    z_raw = df.PULocationID
                    z = pd.to_numeric(z_raw, errors='coerce')
                    in_month = t.ge(start) & t.lt(end)
                    in_project = t.ge(start_all) & t.lt(end_all)
                    # Chỉ nhận mã nguyên 1–263 cho vùng địa lý; 264/265 ghi riêng là chưa xác định.
                    valid_zone = z.between(1, 263) & z.eq(z.round())
                    unknown_zone = z.isin([264, 265])
                    invalid_zone = z_raw.notna() & ~(valid_zone | unknown_zone)
                    # Thời gian gốc là giờ địa phương chưa gắn múi giờ, không được coi sẵn là UTC.
                    # New York chuyển giờ ngày 12/03/2023: 02h–03h không tồn tại.
                    # Bước này chỉ phát hiện, chưa chuyển đổi hoặc sửa thời gian.
                    dst = t.ge('2023-03-12 02:00') & t.lt('2023-03-12 03:00')
                    valid = in_month & valid_zone & ~dst
                    # Mỗi mask là chuỗi True/False theo từng dòng; sum đếm số True.
                    # valid_time_zone_in_month là ứng viên hợp lệ, chưa phải kết quả làm sạch.
                    for key, mask in [('pickup_missing', t.isna()),
                                      ('pickup_outside_file_month', t.notna() & ~in_month),
                                      ('pickup_outside_project_period', t.notna() & ~in_project),
                                      ('pickup_zone_missing', z_raw.isna()),
                                      ('pickup_zone_invalid', invalid_zone),
                                      ('pickup_zone_unknown_264_265', unknown_zone),
                                      ('nonexistent_local_hour', dst),
                                      ('valid_time_zone_in_month', valid)]:
                        counts[key] += int(mask.sum())
                    # Ghi min/max trên cả dữ liệu gốc để thấy rõ những năm/ngày bất thường.
                    if t.notna().any():
                        lo, hi = t.min(), t.max()
                        earliest = lo if earliest is None else min(earliest, lo)
                        latest = hi if latest is None else max(latest, hi)
                    # Kiểm tra giờ trả để mô tả chất lượng; bước 2 không mặc định loại
                    # các chuyến này nếu giờ đón và vùng vẫn dùng được.
                    if dropoff in df:
                        td = pd.to_datetime(df[dropoff], errors='coerce')
                        counts['dropoff_missing'] += int(td.isna().sum())
                        counts['dropoff_before_pickup'] += int((td < t).sum())
                        counts['trip_duration_over_24h'] += int(((td-t) > pd.Timedelta(hours=24)).sum())
                    # value_counts đếm theo vùng/giờ trong lô, rồi cộng vào thống kê cả file.
                    # Giữ cả NULL ở thống kê vùng để không che giấu dữ liệu thiếu.
                    for k, v in z_raw.value_counts(dropna=False).items():
                        # Giữ cả chuỗi lỗi và mã vô cực để báo cáo, không ép int vô điều kiện.
                        if not pd.isna(k):
                            try:
                                numeric_key = float(k)
                                key = str(int(numeric_key)) if numeric_key.is_integer() else str(k)
                            except (ValueError, TypeError, OverflowError):
                                key = str(k)
                        else:
                            key = 'NULL'
                        zone_counts[key] = zone_counts.get(key, 0) + int(v)
                    for k, v in t[in_month].dt.floor('h').value_counts().items():
                        hour_counts[k] = hour_counts.get(k, 0) + int(v)
                # Tạo các giờ cần có trong tháng để phát hiện giờ không có bản ghi toàn nguồn.
                # Không có bản ghi không tự chứng minh nguồn bị thiếu hoặc không có khách.
                expected = pd.date_range(start, end, inclusive='left', freq='h')
                # Loại giờ địa phương không tồn tại khỏi số giờ kỳ vọng.
                expected = expected[expected != pd.Timestamp('2023-03-12 02:00')]
                counts.update(service=service, month=month, file=path.name,
                              bytes=path.stat().st_size, columns=len(names),
                              pickup_min=str(earliest), pickup_max=str(latest),
                              local_hours_with_no_pickups=sum(hour_counts.get(t, 0) == 0 for t in expected),
                              expected_local_hours=len(expected))
                # Hoàn tất một file: lưu số liệu và schema từng cột để so các tháng.
                summaries.append(counts)
                for field in pf.schema_arrow:
                    n=field.name
                    columns.append(dict(service=service, month=month, file=path.name, column=n,
                                        dtype=str(field.type), null_count=nulls[n],
                                        # File rỗng không có mẫu để tính tỷ lệ, dùng null thay vì chia 0.
                                        null_pct=100*nulls[n]/counts['rows'] if counts['rows'] else None,
                                        nonfinite_count=nonfinite[n], negative_count=negative[n]))
                zones.extend(dict(service=service, month=month, zone_id=k, rows=v) for k,v in zone_counts.items())
                hours.extend(dict(service=service, month=month, local_hour=str(t), rows=hour_counts.get(t, 0)) for t in expected)
                print(f'{path.name}: {counts["rows"]:,} rows scanned', flush=True)
            # Ghi lỗi để còn kiểm tra các file khác; người đọc phải kiểm tra số file thành công.
            except Exception as exc:
                issues.append({'file':str(path), 'error':str(exc)})
    # Xuất CSV UTF-8 có BOM để Excel thường hiển thị đúng tiếng Việt.
    # read_errors.csv vẫn có header khi không phát sinh lỗi để có thể đọc lại bằng pandas.
    for name, records in [('file_summary',summaries),('column_quality',columns),('pickup_zone_counts',zones),('hour_coverage',hours),('read_errors',issues)]:
        # File lỗi luôn có header để pd.read_csv đọc được cả khi không có lỗi.
        frame = pd.DataFrame(records, columns=['file', 'error']) if name == 'read_errors' else pd.DataFrame(records)
        frame.to_csv(output / f'{name}.csv', index=False, encoding='utf-8-sig')
    # Manifest ghi phiên bản môi trường và giới hạn của audit; không chứa mô hình.
    manifest=dict(created_utc=datetime.now(timezone.utc).isoformat(), python=platform.python_version(),
                  pandas=pd.__version__, pyarrow=pa.__version__, read_only=True,
                  successful_files=len(summaries), errors=issues,
                  status='completed' if len(summaries) == 12 and not issues else 'incomplete',
                  notes=['Null/nonfinite/negative counts cover all columns; time and zone checks cover every row.',
                         'Counts of different issues overlap; do not sum them as rows to remove.',
                         'Unknown zones 264/265 are separate from invalid codes outside 1..265.',
                         'No duplicate trip deletion: no unique trip ID; identical time/zone can be real distinct trips.',
                         'Zero observed hours do not establish source completeness.',
                         'valid_time_zone_in_month is a candidate count, not an executed cleaning result.'])
    (output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(manifest,ensure_ascii=False))
    # Trả trạng thái cho CLI: có file lỗi/thiếu phải báo mã thoát khác 0.
    return manifest


# Chỉ chạy audit khi gọi trực tiếp file, không chạy khi import hàm từ nơi khác.
# parents[2] là thư mục dự án vì file nằm trong Chuan_bi_chung/<bước>/.
# --root và --output cho phép thay vị trí đầu vào/đầu ra; mặc định kết quả ở Ket_qua/.
if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'Ket_qua')
    args=parser.parse_args()
    result = audit(args.root,args.output)
    raise SystemExit(0 if result['status'] == 'completed' else 1)

# ============================================================================
# TỔNG KẾT FILE — ĐẦU VÀO / ĐẦU RA / DÙNG Ở BƯỚC NÀO
# ============================================================================
# ĐẦU VÀO:
# - <dự án>/data_yellow/yellow_tripdata_2023-01.parquet ... 2023-06.parquet.
# - <dự án>/data_green/green_tripdata_2023-01.parquet ... 2023-06.parquet.
# - Cột tối thiểu: tpep_pickup_datetime hoặc lpep_pickup_datetime, PULocationID.
# - Không cần file train có sẵn; đây là các chuyến xe gốc.
#
# ĐẦU RA tại Chuan_bi_chung/01_Kiem_tra_du_lieu/Ket_qua/:
# - file_summary.csv: số dòng, thời gian, số lỗi theo file.
# - column_quality.csv: kiểu cột, số null, số không hữu hạn, số âm.
# - pickup_zone_counts.csv: tần suất mã vùng; hour_coverage.csv: bao phủ theo giờ.
# - read_errors.csv: lỗi đọc; manifest.json: môi trường và trạng thái kiểm tra.
# - Hàm audit trả manifest (trạng thái), không trả bảng dữ liệu; các bảng ghi ra file.
# - CLI trả mã 1 nếu có file thiếu/lỗi; file rỗng đọc được nhưng sẽ có 0 dòng.
# - Báo cáo .md trong Ket_qua được tổng hợp riêng, script không tự sinh lại báo cáo.
#
# DÙNG TIẾP:
# - Bước 2 (02_Lam_sach_du_lieu/prepare_hourly.py) đọc lại dữ liệu gốc để xử lý,
#   đồng thời đọc file_summary.csv để đối chiếu tổng chuyến hợp lệ sau làm sạch.
# - Các CSV còn lại giúp giải thích chính sách và minh họa trong báo cáo/bảo vệ.
# - Audit KHÔNG sửa/xóa chuyến và KHÔNG tạo đặc trưng hoặc huấn luyện mô hình.

