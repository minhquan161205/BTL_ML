"""BƯỚC 3: CHỌN TỐI ĐA 10 VÙNG CHO MỖI DATASET, CHỈ BẰNG THÁNG 1.

Mỗi vùng phải có đủ 744 giờ số đếm, hoạt động ít nhất 28/31 ngày,
trung bình ít nhất 1 lượt/giờ và không quá 50% giờ bằng 0.
Đây là quy tắc phạm vi do nhóm chọn, không phải yêu cầu bắt buộc của giảng viên.
Trong các vùng đạt điều kiện, lấy tối đa 10 vùng có tổng lượt tháng 1 lớn nhất;
nếu bằng tổng lượt thì ưu tiên mã vùng nhỏ hơn để kết quả luôn tái lập.
Nếu thiếu 10 vùng đạt chuẩn thì giữ ít hơn, không tự nới tiêu chí.

Chạy: python Chuan_bi_chung/03_Chon_khu_vuc/select_zones.py
"""
from pathlib import Path
import argparse
import json
import math
from datetime import datetime, timezone
import pandas as pd

TZ = 'America/New_York'
JAN_START = pd.Timestamp('2023-01-01', tz=TZ)
JAN_END = pd.Timestamp('2023-02-01', tz=TZ)
RULES = dict(max_zones=10, min_active_days=28, min_mean_pickups_per_hour=1.0,
             max_zero_hour_fraction=0.5, require_full_january=True)
PERIOD_END = pd.Timestamp('2023-07-01', tz=TZ)
HOURLY_COLUMNS = ['service_type', 'zone_id', 'target_hour', 'pickup_count', 'quality_flag']


def validate_rules(rules):
    """Báo lỗi cấu hình rõ ràng, không để head(-1) âm thầm chọn sai số vùng."""
    if set(rules) != set(RULES):
        raise ValueError('Rules must contain exactly the documented keys')
    for key, low, high in [('max_zones',1,263), ('min_active_days',1,31)]:
        value = rules[key]
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise ValueError(f'Invalid rule: {key}')
    for key, low, high in [('min_mean_pickups_per_hour',0,float('inf')),
                           ('max_zero_hour_fraction',0,1)]:
        value = rules[key]
        if isinstance(value, bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f'Invalid rule: {key}')
    # Đầy đủ tháng 1 là điều kiện bắt buộc của thiết kế này, không hỗ trợ tắt ngầm.
    if rules['require_full_january'] is not True:
        raise ValueError('Full January coverage is required by this selection design')


def validate_counts(counts):
    """Cho phép null để báo thiếu nguồn; số đã biết phải là số nguyên hữu hạn >=0."""
    if not pd.api.types.is_numeric_dtype(counts.dtype) or pd.api.types.is_bool_dtype(counts.dtype):
        raise ValueError('pickup_count must be numeric')
    known = counts.dropna()
    if not all(math.isfinite(float(x)) for x in known) or known.lt(0).any() or known.ne(known.round()).any():
        raise ValueError('pickup_count must contain finite nonnegative integers or null')


def rank_january(hourly, rules=None):
    """Nhận bảng vùng–giờ của MỘT loại taxi; trả thống kê tháng 1 và mã vùng chọn.

    Hàm tự lọc tháng 1 trước khi tính mọi thống kê. Các giá trị ngoài tháng 1
    không tham gia quyết định, kể cả khi người gọi truyền bảng đủ sáu tháng.
    """
    rules = dict(RULES if rules is None else rules)
    validate_rules(rules)
    required = {'zone_id', 'target_hour', 'pickup_count', 'quality_flag'}
    if not required.issubset(hourly.columns):
        raise ValueError('Missing required hourly columns')
    if not isinstance(hourly.target_hour.dtype, pd.DatetimeTZDtype):
        raise ValueError('target_hour must be timezone-aware')
    if hourly.target_hour.isna().any():
        raise ValueError('Missing target_hour cannot be assigned to a selection period')
    # Đổi cách hiển thị về New York nhưng không thay thời điểm thực.
    local = hourly.target_hour.dt.tz_convert(TZ)
    jan = hourly.loc[local.ge(JAN_START) & local.lt(JAN_END)].copy()
    if jan.empty:
        raise ValueError('No January data available')
    if jan.duplicated(['zone_id', 'target_hour']).any():
        raise ValueError('Duplicate January zone-hour keys')
    validate_counts(jan.pickup_count)
    if not pd.api.types.is_numeric_dtype(jan.zone_id.dtype) or pd.api.types.is_bool_dtype(jan.zone_id.dtype) or jan.zone_id.isna().any() or not (jan.zone_id.between(1,263) & jan.zone_id.eq(jan.zone_id.round())).all():
        raise ValueError('zone_id must be an integer code 1..263')
    if 'service_type' in jan and (jan.service_type.isna().any() or jan.service_type.nunique() != 1):
        raise ValueError('Rank one service at a time')
    # Tính theo NGÀY địa phương, không phải ngày UTC.
    jan['local_date'] = jan.target_hour.dt.tz_convert(TZ).dt.date
    expected_grid = pd.date_range(JAN_START, JAN_END, freq='h', inclusive='left')
    expected_hours = len(expected_grid)
    expected_days = 31
    rows = []
    for zone, group in jan.groupby('zone_id', observed=True):
        counts = group.pickup_count
        known = counts.notna()
        quality_ok = ((group.quality_flag.eq('observed_pickups') & counts.gt(0)) |
                      (group.quality_flag.eq('assumed_zero_source_complete') & counts.eq(0))).fillna(False)
        # Giờ điền 0 của bước 2 được coi là biết theo giả định đã ghi rõ;
        # giờ thiếu bằng chứng nguồn hoặc cờ lạ không đạt điều kiện đầy đủ.
        # Có 744 dòng chưa đủ: phải đúng 744 mốc ĐẦU GIỜ, không phải 00:30, 01:30...
        actual_grid = pd.DatetimeIndex(group.target_hour.dt.tz_convert(TZ)).as_unit('ns').sort_values()
        complete = actual_grid.equals(expected_grid) and bool((known & quality_ok).all())
        active_days = int(group.loc[counts.gt(0).fillna(False), 'local_date'].nunique())
        zero_hours = int(counts.eq(0).sum())
        usable_hours = int(known.sum())
        zero_fraction = zero_hours/usable_hours if usable_hours else None
        mean = float(counts.mean()) if usable_hours else None
        reasons = []
        if not complete:
            reasons.append('incomplete_january')
        if active_days < rules['min_active_days']:
            reasons.append('too_few_active_days')
        if mean is None or mean < rules['min_mean_pickups_per_hour']:
            reasons.append('low_mean_pickups')
        if zero_fraction is None or zero_fraction > rules['max_zero_hour_fraction']:
            reasons.append('too_many_zero_hours')
        rows.append(dict(zone_id=int(zone), january_rows=len(group), expected_hours=expected_hours,
                         usable_hours=usable_hours, active_days=active_days, expected_days=expected_days,
                         total_pickups=int(counts.sum()), mean_pickups_per_hour=mean,
                         zero_hours=zero_hours, zero_hour_fraction=zero_fraction,
                         eligible=not reasons, rejection_reasons=';'.join(reasons)))
    stats = pd.DataFrame(rows).sort_values(['total_pickups','zone_id'], ascending=[False,True]).reset_index(drop=True)
    # Chỉ xếp hạng và cắt top-k sau khi đã lọc đủ điều kiện.
    candidates = stats.loc[stats.eligible].copy()
    ids = candidates.head(rules['max_zones']).zone_id.astype(int).tolist()
    if not ids:
        raise ValueError('No zone meets predefined January criteria; review scope explicitly')
    stats['selected'] = stats.zone_id.isin(ids)
    stats['eligible_rank'] = stats.zone_id.map({int(z):i+1 for i,z in enumerate(candidates.zone_id)}).astype('Int64')
    return stats, ids


def select_zones(input_directory, output_directory):
    """Ghi danh sách đã cố định và lọc bảng sáu tháng theo danh sách đó."""
    input_directory, output_directory = Path(input_directory).resolve(), Path(output_directory).resolve()
    if input_directory == output_directory or input_directory.is_relative_to(output_directory) or output_directory.is_relative_to(input_directory):
        raise ValueError('Input/output directories must be separate')
    # Bảo vệ hai thư mục dữ liệu gốc khi người dùng chỉ định --output tùy ý.
    project_root = Path(__file__).resolve().parents[2]
    for name in ('data_yellow','data_green'):
        raw = (project_root/name).resolve()
        if output_directory == raw or output_directory.is_relative_to(raw) or raw.is_relative_to(output_directory):
            raise ValueError('Output must not overlap raw data directories')
    services = {}
    prepared = []
    expected_grid = pd.date_range(JAN_START, PERIOD_END, freq='h', inclusive='left')
    for service in ('yellow', 'green'):
        source = input_directory/f'{service}_hourly.parquet'
        hourly = pd.read_parquet(source)
        if set(hourly.columns) != set(HOURLY_COLUMNS):
            raise ValueError(f'Hourly schema differs from step 2: {source.name}')
        if hourly.service_type.isna().any() or set(hourly.service_type.unique()) != {service}:
            raise ValueError(f'Wrong service in {source.name}')
        # Quyết định chỉ từ rank_january; các tháng khác chỉ được lọc sau khi có ids.
        stats, ids = rank_january(hourly)
        selected = hourly.loc[hourly.zone_id.isin(ids)].copy()
        selected = selected.sort_values(['zone_id','target_hour']).reset_index(drop=True)
        # Sau khi cố định ids mới kiểm tra đầu ra sáu tháng; dữ liệu tương lai không
        # được dùng để thay vùng đã chọn. Nếu hỏng lưới thì báo lỗi, không chọn bù vùng.
        validate_counts(selected.pickup_count)
        if selected.duplicated(['service_type','zone_id','target_hour']).any() or set(selected.zone_id.unique()) != set(ids):
            raise ValueError(f'Duplicate/missing selected zone keys: {service}')
        for zone, group in selected.groupby('zone_id',observed=True):
            if not pd.DatetimeIndex(group.target_hour.dt.tz_convert(TZ)).as_unit('ns').equals(expected_grid):
                raise ValueError(f'Six-month hourly grid mismatch: {service}, zone {zone}')
        if not selected.quality_flag.isin(['observed_pickups','assumed_zero_source_complete','missing_source_evidence']).all():
            raise ValueError(f'Unknown quality flag: {service}')
        if (selected.pickup_count.isna() != selected.quality_flag.eq('missing_source_evidence')).any():
            raise ValueError(f'Count/null quality flags inconsistent: {service}')
        if not selected.loc[selected.quality_flag.eq('assumed_zero_source_complete'),'pickup_count'].eq(0).all() or not selected.loc[selected.quality_flag.eq('observed_pickups'),'pickup_count'].gt(0).all():
            raise ValueError(f'Observed/zero quality flags inconsistent: {service}')
        prepared.append((service,stats,selected))
        services[service] = dict(selected_zone_ids=ids, eligible_zones=int(stats.eligible.sum()),
                                 selected_count=len(ids), selected_hourly_rows=len(selected),
                                 source=str(source), fewer_than_requested=len(ids)<RULES['max_zones'])
        print(f'{service}: {len(ids)} selected from {int(stats.eligible.sum())} eligible zones; ids={ids}; hourly rows={len(selected):,}',flush=True)
    # Chỉ ghi sau khi CẢ HAI bộ đều kiểm tra thành công: không tạo bản Yellow mới
    # rồi phát hiện Green thiếu file/sai cấu trúc giữa chừng.
    output_directory.mkdir(parents=True, exist_ok=True)
    for service, stats, selected in prepared:
        stats.to_csv(output_directory/f'{service}_january_zone_statistics.csv',index=False,encoding='utf-8-sig')
        stats.loc[stats.selected].to_csv(output_directory/f'{service}_selected_zones.csv',index=False,encoding='utf-8-sig')
        target = output_directory/f'{service}_selected_hourly.parquet'
        selected.to_parquet(target,index=False,compression='zstd')
        pd.testing.assert_frame_equal(pd.read_parquet(target),selected)
    policy = dict(created_utc=datetime.now(timezone.utc).isoformat(),status='completed',selection_period='January 2023 only',
                  timezone=TZ,rules=RULES,rank_by='January total pickups descending, zone ID ascending',
                  frozen_for='all later CV/validation/test comparisons',services=services,
                  limitation='Selected high-activity zones only; not representative of every NYC zone. Zero counts retain source-completeness assumption from step 2.')
    (output_directory/'selected_zones.json').write_text(json.dumps(policy,ensure_ascii=False,indent=2),encoding='utf-8')
    return policy


if __name__ == '__main__':
    shared = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument('--input',type=Path,default=shared/'02_Lam_sach_du_lieu/Ket_qua')
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'Ket_qua')
    args = parser.parse_args()
    select_zones(args.input,args.output)

# ============================================================================
# TỔNG KẾT — ĐẦU VÀO / ĐẦU RA / DÙNG TIẾP
# ============================================================================
# ĐẦU VÀO: hai file yellow_hourly.parquet và green_hourly.parquet của bước 2.
# Mỗi dòng là một vùng–giờ, cần zone_id, target_hour có múi giờ, pickup_count,
# quality_flag, service_type. Không đọc thống kê sáu tháng để chọn vùng.
#
# ĐẦU RA tại 03_Chon_khu_vuc/Ket_qua/:
# - {service}_january_zone_statistics.csv: thống kê, điều kiện và lý do không đạt.
# - {service}_selected_zones.csv: các vùng được chọn và thống kê tháng 1 của chúng.
# - selected_zones.json: quy tắc và danh sách mã vùng cố định cho hai bộ.
# - {service}_selected_hourly.parquet: bảng sáu tháng đã lọc vùng, giữ 5 cột bước 2.
# Hàm rank_january trả (bảng thống kê, danh sách mã vùng); select_zones trả policy.
#
# DÙNG TIẾP: bước 4 đọc hai file selected_hourly để tạo lịch/lag/rolling và nhãn.
# Bước 5–6 và mọi mô hình phải giữ danh sách vùng, không tự chọn lại bằng test.
# Giới hạn: lựa chọn hướng tới vùng hoạt động đều; không suy rộng toàn thành phố.
