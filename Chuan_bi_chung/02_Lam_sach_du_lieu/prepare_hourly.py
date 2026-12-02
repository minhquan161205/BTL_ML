"""BƯỚC 2: LÀM SẠCH VÀ ĐẾM CHUYẾN THEO VÙNG–GIỜ.

Mỗi dòng đầu vào là một chuyến; mỗi dòng đầu ra là tổng lượt đón của một vùng
trong một giờ. Mục tiêu là tạo nhãn số đếm cho bài toán dự báo, không cộng số khách.
Chỉ dùng giờ đón và mã vùng để quyết định giữ chuyến. Dòng không hợp lệ được lưu
riêng trong quarantine với toàn bộ cột gốc, không xóa khỏi file nguồn.

Chạy từ thư mục dự án:
    python Chuan_bi_chung/02_Lam_sach_du_lieu/prepare_hourly.py
Code này chưa chọn 10 vùng, chưa tạo lag/rolling, chưa chia tập và chưa train.
Xem phần TỔNG KẾT cuối file để biết đầu vào, đầu ra và bước sử dụng tiếp.
"""
# Path xử lý đường dẫn; argparse nhận tùy chọn khi chạy; json lưu chính sách.
# pandas xử lý bảng/thời gian; pyarrow đọc/ghi Parquet theo lô để tiết kiệm RAM.
from pathlib import Path
import argparse
import json
from datetime import datetime, timezone
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# Múi giờ địa phương của New York. START được tính, END không được tính: [START, END).
TZ = 'America/New_York'
START, END = pd.Timestamp('2023-01-01'), pd.Timestamp('2023-07-01')


def prepare(root, destination, batch_size=150_000):
    # Kiểm tra tất cả nguồn trước khi ghi để tránh làm dở khi thiếu file tháng sau.
    # Chặn đường dẫn đầu ra trùng/giao với dữ liệu gốc, kể cả khi dùng --output.
    root, destination = Path(root).resolve(), Path(destination).resolve()
    for service in ('yellow', 'green'):
        raw = (root / f'data_{service}').resolve()
        if destination == raw or destination.is_relative_to(raw) or raw.is_relative_to(destination):
            raise ValueError('Output must not overlap raw data directories')
        required_pickup = ('tpep' if service == 'yellow' else 'lpep') + '_pickup_datetime'
        for month in range(1, 7):
            source = raw / f'{service}_tripdata_2023-{month:02}.parquet'
            pf = pq.ParquetFile(source)
            if not {required_pickup, 'PULocationID'}.issubset(pf.schema_arrow.names):
                raise ValueError(f'Required columns absent: {source.name}')
            if any(n in pf.schema_arrow.names for n in ('audit_source_row_number', 'audit_primary_reason')):
                raise ValueError(f'Input already contains quarantine metadata: {source.name}')
    # root là thư mục dự án; destination là Ket_qua của bước 2.
    # batch_size giới hạn số chuyến đọc mỗi lô, không phải số mẫu train.
    destination.mkdir(parents=True, exist_ok=True)
    # quarantine lưu chuyến không đạt quy tắc, để đối chiếu thay vì xóa mất dấu vết.
    qdir = destination / 'quarantine'
    qdir.mkdir(exist_ok=True)
    # Lưới có múi giờ tự bỏ giờ không tồn tại khi chuyển giờ mùa hè.
    # Sáu tháng này có 4.343 giờ thực, không phải 181 × 24 = 4.344 giờ.
    hours = pd.date_range(START, END, inclusive='left', freq='h', tz=TZ)
    # assert dừng chương trình nếu giả định/đối chiếu sai; không phải lệnh sửa dữ liệu.
    assert len(hours) == 4343
    logs, zone_stats, service_stats = [], [], []
    for service in ('yellow', 'green'):
        # Chọn đúng tên cột giờ đón của từng dịch vụ. accumulator cộng số chuyến
        # theo vùng–giờ; source_hour_counts theo dõi giờ có bản ghi toàn nguồn.
        pickup = ('tpep' if service == 'yellow' else 'lpep') + '_pickup_datetime'
        accumulator = None
        source_hour_counts = pd.Series(dtype='int64')
        for month in range(1, 7):
            source = root / f'data_{service}' / f'{service}_tripdata_2023-{month:02}.parquet'
            pf = pq.ParquetFile(source)
            start = pd.Timestamp(2023, month, 1)
            end = start + pd.offsets.MonthBegin(1)
            qpath = qdir / source.name
            writer = None
            # Nếu chạy lại: thay đúng file cách ly sinh từ lần trước; không đụng file gốc.
            if qpath.exists():
                qpath.unlink()  # Chỉ thay tệp cách ly sinh ra, không xóa dữ liệu nguồn.
            # Nhật ký theo file. Các cột nhóm lỗi có thể giao nhau; quarantined_rows
            # là số dòng cách ly thực tế nên không bị đếm hai lần.
            row_log = dict(service_type=service, source_file=source.name, month=month,
                           raw_rows=0, kept_rows=0, quarantined_rows=0,
                           missing_pickup=0, outside_source_month=0,
                           missing_zone=0, unknown_zone_264_265=0,
                           invalid_zone=0, invalid_local_time=0)
            try:
                # Đọc cả cột gốc bằng Arrow để lưu nguyên vẹn dòng cách ly; chỉ đổi
                # hai cột cần tính toán sang pandas, không tải cả sáu tháng vào RAM.
                for batch in pf.iter_batches(batch_size=batch_size):
                    table = pa.Table.from_batches([batch])
                    df = table.select([pickup, 'PULocationID']).to_pandas()
                    # t: giờ đón; z: mã vùng. Giá trị thời gian không đọc được trở thành NaT.
                    t = pd.to_datetime(df[pickup], errors='coerce')
                    z_raw = df['PULocationID']
                    z = pd.to_numeric(z_raw, errors='coerce')
                    # GẮN múi giờ cho đồng hồ địa phương bằng tz_localize, không coi sẵn là UTC.
                    # nonexistent/ambiguous=NaT: cách ly giờ không tồn tại hoặc không xác định
                    # được duy nhất; không tự dịch giờ để che lỗi.
                    # Chỉ gắn múi giờ cho dòng trong tháng: năm sai cực xa không được
                    # phép làm tràn kiểu timestamp trước khi kịp cách ly vì lệch tháng.
                    in_month = t.ge(start) & t.lt(end)
                    local = t.where(in_month).dt.tz_localize(TZ, nonexistent='NaT', ambiguous='NaT')
                    # Mặt nạ True/False cho từng điều kiện lỗi.
                    # ge/lt = >= / <; between kiểm tra khoảng; eq(round()) kiểm tra mã nguyên.
                    # 264/265 nằm trong khoảng 1–265 nhưng vẫn bị loại bởi unknown_zone.
                    masks = {
                        'missing_pickup': t.isna(),
                        'outside_source_month': t.notna() & ~(t.ge(start) & t.lt(end)),
                        'missing_zone': z_raw.isna(),
                        'unknown_zone_264_265': z.isin([264, 265]),
                        'invalid_zone': z_raw.notna() & ~(z.between(1, 265) & z.eq(z.round())),
                        'invalid_local_time': in_month & local.isna(),
                    }
                    # Mỗi dòng chỉ nhận lý do ĐẦU TIÊN theo thứ tự masks để ghi cách ly.
                    # row_log vẫn ghi mọi nhóm lỗi mà dòng đó mắc phải. Lý do rỗng = giữ lại.
                    # '&' là đồng thời; '~keep' là phủ định, tức các dòng phải cách ly.
                    reasons = pd.Series('', index=df.index, dtype='string')
                    for name, mask in masks.items():
                        row_log[name] += int(mask.sum())
                        reasons.loc[mask & reasons.eq('')] = name
                    keep = reasons.eq('')
                    row_log['raw_rows'] += len(df)
                    row_log['kept_rows'] += int(keep.sum())
                    row_log['quarantined_rows'] += int((~keep).sum())
                    if (~keep).any():
                        # Giữ toàn bộ cột gốc của dòng cách ly, thêm vị trí dòng và lý do chính.
                        rejected = table.filter(pa.array((~keep).to_numpy()))
                        # Số dòng gốc bắt đầu từ 1, tính bù số lô đã đọc để truy ngược về file nguồn.
                        rejected = rejected.append_column('audit_source_row_number', pa.array(
                            [row_log['raw_rows']-len(df)+int(i)+1 for i in df.index[~keep]], type=pa.int64()))
                        rejected = rejected.append_column('audit_primary_reason', pa.array(reasons[~keep].tolist(), type=pa.string()))
                        # Tạo writer khi gặp dòng lỗi đầu tiên; ghi nối các lô vào một Parquet.
                        # zstd là kiểu nén, không thay đổi số liệu.
                        if writer is None:
                            writer = pq.ParquetWriter(qpath, rejected.schema, compression='zstd')
                        writer.write_table(rejected)
                    if keep.any():
                        # Quy về UTC để làm tròn đầu giờ bằng floor, rồi đổi lại giờ New York.
                        # Ví dụ 08:35 thành 08:00; nhãn đếm các chuyến trong [08:00, 09:00).
                        target = local[keep].dt.tz_convert('UTC').dt.floor('h').dt.tz_convert(TZ)
                        clean = pd.DataFrame({'zone_id': z[keep].astype('int16'), 'target_hour': target})
                        # size() đếm SỐ CHUYẾN trong mỗi nhóm, không cộng passenger_count.
                        # add(..., fill_value=0) cộng các nhóm giữa lô; không phải điền giờ trống.
                        counts = clean.groupby(['zone_id', 'target_hour']).size()
                        accumulator = counts if accumulator is None else accumulator.add(counts, fill_value=0)
                    # Kiểm tra có chuyến ở giờ đó trên TOÀN NGUỒN, kể cả vùng chưa xác định.
                    # Đây chỉ là bằng chứng hoạt động nguồn, không bảo đảm mọi chuyến đều được báo.
                    coverage_ok = local.notna() & t.ge(start) & t.lt(end)
                    observed = local[coverage_ok].dt.tz_convert('UTC').dt.floor('h').dt.tz_convert(TZ).value_counts()
                    source_hour_counts = source_hour_counts.add(observed, fill_value=0)
            # Luôn đóng file cách ly kể cả khi có lỗi ghi; lỗi thực thi vẫn được báo ra ngoài.
            finally:
                if writer is not None:
                    writer.close()
            # Đối chiếu từng file: đã đọc đủ, giữ + cách ly = gốc, cách ly ghi đủ dòng.
            assert row_log['raw_rows'] == pf.metadata.num_rows
            assert row_log['raw_rows'] == row_log['kept_rows'] + row_log['quarantined_rows']
            if row_log['quarantined_rows']:
                assert pq.ParquetFile(qpath).metadata.num_rows == row_log['quarantined_rows']
            logs.append(row_log)
            print(f'{source.name}: kept {row_log["kept_rows"]:,}; quarantine {row_log["quarantined_rows"]:,}', flush=True)
        # Tạo mọi cặp 263 vùng × 4.343 giờ. Chưa chọn vùng để train ở bước này.
        # reindex thêm cặp chưa có chuyến, ban đầu mang giá trị thiếu (chưa mặc định là 0).
        grid = pd.MultiIndex.from_product([range(1, 264), hours], names=['zone_id', 'target_hour'])
        # Nếu toàn bộ chuyến bị cách ly hoặc file rỗng, vẫn tạo được lưới hợp lệ.
        # Không có quan sát toàn nguồn: giữ null và cờ thiếu nguồn, không tự điền 0.
        if accumulator is None:
            accumulator = pd.Series(index=grid[:0], dtype='int64')
        positive = accumulator.astype('int64')
        counts = positive.reindex(grid)
        output = counts.rename('pickup_count').reset_index()
        output.insert(0, 'service_type', service)
        # coverage: toàn nguồn có bản ghi ở giờ đó; had_pickups: vùng đó có chuyến hợp lệ.
        # Chỉ điền 0 cho vùng không có chuyến khi giờ toàn nguồn có bằng chứng hoạt động,
        # dựa trên GIẢ ĐỊNH nguồn tháng đầy đủ; gắn cờ để minh bạch giả định này.
        coverage = output['target_hour'].map(source_hour_counts).fillna(0).gt(0)
        had_pickups = output.pickup_count.notna()
        output.loc[~had_pickups & coverage, 'pickup_count'] = 0
        # Int64 (I hoa) cho phép giữ null nếu không có bằng chứng nguồn; int16 đủ chứa mã vùng.
        output['pickup_count'] = output.pickup_count.astype('Int64')
        output['zone_id'] = output.zone_id.astype('int16')
        # Ba trạng thái: có lượt thật / 0 theo giả định / thiếu bằng chứng toàn nguồn.
        # quality_flag phục vụ kiểm tra chất lượng, không mặc định đưa vào X khi train,
        # vì observed/zero phụ thuộc số đếm giờ mục tiêu và có thể gây rò rỉ nhãn.
        output['quality_flag'] = 'observed_pickups'
        output.loc[~had_pickups & coverage, 'quality_flag'] = 'assumed_zero_source_complete'
        output.loc[~had_pickups & ~coverage, 'quality_flag'] = 'missing_source_evidence'
        output.quality_flag = output.quality_flag.astype('category')
        # Đảm bảo khóa duy nhất, số đếm không âm, tổng đếm khớp chuyến giữ và đủ lưới giờ.
        assert not output.duplicated(['service_type','zone_id','target_hour']).any()
        assert output.pickup_count.dropna().ge(0).all()
        kept = sum(r['kept_rows'] for r in logs if r['service_type'] == service)
        assert int(output.pickup_count.sum()) == kept
        assert len(output) == 263 * 4343
        # Đọc thống kê bước 1 để đối chiếu độc lập tổng chuyến đạt quy tắc.
        # Nếu không có file audit, bỏ đối chiếu này nhưng các kiểm tra trong bước 2 vẫn chạy.
        audit_path = root / 'Chuan_bi_chung/01_Kiem_tra_du_lieu/Ket_qua/file_summary.csv'
        if audit_path.exists():
            audit = pd.read_csv(audit_path)
            expected = int(audit.loc[audit.service.eq(service), 'valid_time_zone_in_month'].sum())
            assert kept == expected, (service, kept, expected)
        # Ghi dữ liệu chính, đọc lại metadata để xác nhận số dòng đã ghi.
        filepath = destination / f'{service}_hourly.parquet'
        output.to_parquet(filepath, index=False, compression='zstd')
        check = pq.ParquetFile(filepath)
        assert check.metadata.num_rows == len(output)
        # Thống kê MÔ TẢ cả sáu tháng, không dùng để chọn vùng vì có dữ liệu test.
        # usable_hours đếm giờ có pickup_count không-null (kể cả 0 giả định),
        # không phải số giờ có chuyến thật. zero_hours mới là số giờ có số đếm bằng 0.
        stats = output.groupby('zone_id', observed=True).agg(
            total_pickups=('pickup_count','sum'), zero_hours=('pickup_count',lambda x:int(x.eq(0).sum())),
            usable_hours=('pickup_count','count'))
        for zone, row in stats.iterrows():
            zone_stats.append(dict(service_type=service, zone_id=int(zone), **{k:int(v) for k,v in row.items()}))
        slogs = [r for r in logs if r['service_type']==service]
        service_stats.append(dict(service_type=service, raw_rows=sum(r['raw_rows'] for r in slogs),
                                  kept_trips=kept, quarantined_trips=sum(r['quarantined_rows'] for r in slogs),
                                  hourly_rows=len(output), zones=263, hours=4343,
                                  observed_pickup_hours=int(had_pickups.sum()),
                                  assumed_zero_hours=int((~had_pickups & coverage).sum()),
                                  missing_source_hours=int((~had_pickups & ~coverage).sum()),
                                  output_bytes=filepath.stat().st_size))
    # Xuất nhật ký, tổng hợp và chính sách. CSV UTF-8 có BOM để dễ mở bằng Excel.
    pd.DataFrame(logs).to_csv(destination/'cleaning_log.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(service_stats).to_csv(destination/'service_summary.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(zone_stats).to_csv(destination/'zone_statistics_all_six_months.csv',index=False,encoding='utf-8-sig')
    # Ghi lại giả định, quy tắc DST và lưu ý định nghĩa lag cho người làm bước 4.
    policy = dict(created_utc=datetime.now(timezone.utc).isoformat(),timezone=TZ,
                  source_start='2023-01-01',source_end_exclusive='2023-07-01',
                  preserve_raw=True,keep_rule='within filename month AND integer zone 1..263 AND valid local pickup time',
                  outside_month_policy='quarantine; do not reassign to neighboring files',
                  null_unused_fields_policy='retain trips with valid pickup time and zone',
                  duplicate_policy='no deduplication without unique trip identity',
                  zero_policy='Assume complete monthly source for a globally observed hour; flag inferred zeros explicitly. Global presence cannot prove completeness.',
                  time_policy='timezone-aware America/New_York; spring-forward hour absent; no ambiguous fall-back hours in this period',
                  future_features_note='shift(24/168) means elapsed hours on this grid; local same-clock-time day/week lags require calendar-aware lookup across DST',
                  zone_selection='none; full 1..263 grid; six-month zone statistics are descriptive only, not for selecting zones',
                  services=service_stats)
    (destination/'processing_policy.json').write_text(json.dumps(policy,ensure_ascii=False,indent=2),encoding='utf-8')
    print(pd.DataFrame(service_stats).to_string(index=False),flush=True)


# Chỉ thực thi khi gọi trực tiếp file. Mặc định tìm dữ liệu từ thư mục dự án
# (parents[2]) và ghi Ket_qua cạnh code; có thể đổi bằng --root và --output.
if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'Ket_qua')
    args=parser.parse_args()
    prepare(args.root,args.output)

# ============================================================================
# TỔNG KẾT FILE — ĐẦU VÀO / ĐẦU RA / DÙNG Ở BƯỚC NÀO
# ============================================================================
# ĐẦU VÀO:
# - 12 file Parquet gốc tại <dự án>/data_yellow/ và <dự án>/data_green/, tháng 1–6.
# - Cột tính toán: giờ đón tpep/lpep_pickup_datetime và PULocationID.
# - File bước 1: Chuan_bi_chung/01_Kiem_tra_du_lieu/Ket_qua/file_summary.csv,
#   nếu có, dùng đối chiếu số chuyến đạt quy tắc (không thay thế dữ liệu gốc).
#
# ĐẦU RA tại Chuan_bi_chung/02_Lam_sach_du_lieu/Ket_qua/:
# - yellow_hourly.parquet, green_hourly.parquet: bảng vùng–giờ, 5 cột:
#   service_type: yellow/green; zone_id: mã vùng nguyên 1–263;
#   target_hour: đầu giờ có múi giờ America/New_York;
#   pickup_count: số chuyến đón trong giờ, nhãn gốc để dự báo;
#   quality_flag: trạng thái quan sát/điền 0/thiếu bằng chứng nguồn.
# - quarantine/<tên file gốc>.parquet: dòng cách ly giữ các cột gốc, thêm
#   audit_source_row_number (bắt đầu 1) và audit_primary_reason (lý do chính).
# - cleaning_log.csv: số dòng và vấn đề từng file; service_summary.csv: tổng mỗi bộ.
# - zone_statistics_all_six_months.csv: mô tả vùng toàn kỳ, KHÔNG dùng chọn vùng.
# - processing_policy.json: quy tắc và giả định để tái lập/giải thích.
# - Hàm prepare không return bảng; kết quả được ghi vào các file trên.
# - Báo cáo .md trong Ket_qua được tổng hợp riêng, script không tự sinh lại báo cáo.
#
# DÙNG TIẾP:
# - Bước 3 (03_Chon_khu_vuc) đọc hai file hourly, CHỈ lọc tháng 1 để chọn vùng;
#   sau đó giữ danh sách đó cho toàn kỳ. Không chọn theo thống kê cả sáu tháng.
# - Bước 4 (04_Tao_dac_trung) dùng các vùng đã chọn để tạo lịch, lag và rolling;
#   nhãn y lấy từ pickup_count, không dùng quality_flag như đặc trưng dự đoán.
# - Bước 5 chia tập và fit tiền xử lý; dữ liệu này chưa phải X_train đã chuẩn hóa.
# - Giữ nhật ký/cách ly để trả lời giảng viên vì sao một dòng được giữ hoặc loại.
#
# LƯU Ý GIỜ MÙA HÈ:
# - shift(24/168) là 24/168 GIỜ THỰC trên lưới. Cùng giờ địa phương hôm trước/tuần
#   trước cần tra theo lịch riêng khi đi qua mốc DST; không đồng nhất hai cách đó.

