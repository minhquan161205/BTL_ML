"""BƯỚC 4: TẠO ĐẶC TRƯNG DỰ BÁO MỘT GIỜ TỚI, KHÔNG DÙNG TƯƠNG LAI.

Dòng target_hour=t có nhãn là số chuyến trong [t,t+1 giờ thực).
Ví dụ tại 17h: lag_1 là số chuyến 16–17h, KHÔNG phải số chuyến 17–18h.
lag_24/168 là 24/168 GIỜ THỰC trước t trên lưới có múi giờ. Khi qua mốc
đổi giờ mùa hè, chúng có thể khác cùng giờ đồng hồ hôm trước/tuần trước.

Chạy: python Chuan_bi_chung/04_Tao_dac_trung/build_features.py
Không chọn lại vùng, không fit scaler/encoder, không chia tập hoặc train.
"""
from pathlib import Path
import argparse
import json
import math
import hashlib
from datetime import datetime, timezone
import pandas as pd

TZ = 'America/New_York'
KEYS = ['service_type', 'zone_id', 'target_hour']
CATEGORICAL = ['zone_id', 'hour', 'day_of_week', 'is_weekend']
LAGS = [1, 2, 24, 168]
NUMERIC = [f'lag_{n}' for n in LAGS] + ['rolling_mean_24']
FEATURE_GROUPS = {'F0': CATEGORICAL, 'F_lag': CATEGORICAL + NUMERIC[:-1],
                  'F1': CATEGORICAL + NUMERIC}


def build_features(hourly):
    """Nhận bảng vùng–giờ, trả bảng có đặc trưng; dùng lại hàm này khi dự đoán.

    Có thể truyền nhiều dịch vụ/vùng: mọi phép trễ nhóm theo đúng cả hai khóa.
    Không bỏ dòng trong hàm để giữ lịch sử cho các giờ sau. history_ready chỉ
    phụ thuộc đặc trưng đã biết, không phụ thuộc nhãn của giờ đang dự đoán.
    """
    required = set(KEYS + ['pickup_count', 'quality_flag'])
    if not hourly.columns.is_unique or not required.issubset(hourly.columns):
        raise ValueError('Missing input columns from step 3')
    if hourly.empty:
        raise ValueError('Hourly input is empty')
    if not isinstance(hourly.target_hour.dtype, pd.DatetimeTZDtype) or hourly[KEYS].isna().any().any():
        raise ValueError('Keys must be non-null and target_hour timezone-aware')
    if not hourly.service_type.isin(['yellow','green']).all():
        raise ValueError('Unknown taxi service')
    zones = hourly.zone_id
    if not pd.api.types.is_numeric_dtype(zones) or pd.api.types.is_bool_dtype(zones) or pd.api.types.is_complex_dtype(zones) or not (zones.between(1,263) & zones.eq(zones.round())).all():
        raise ValueError('Zone codes must be integers 1..263')
    counts = hourly.pickup_count
    if not pd.api.types.is_numeric_dtype(counts) or pd.api.types.is_bool_dtype(counts) or pd.api.types.is_complex_dtype(counts):
        raise ValueError('pickup_count must be numeric')
    known = counts.dropna()
    if not all(math.isfinite(float(v)) for v in known) or known.lt(0).any() or known.ne(known.round()).any():
        raise ValueError('Invalid pickup counts')
    # Shift/rolling dùng float64 để biểu diễn NaN. Chặn số quá lớn không còn
    # biểu diễn số nguyên chính xác; lượt taxi thực tế thấp hơn giới hạn này rất xa.
    if known.gt(2**53-1).any():
        raise ValueError('Pickup count exceeds exact integer range for float64 features')
    # Kiểm tra ý nghĩa cờ để không coi dữ liệu thiếu là số 0 thực.
    flags = hourly.quality_flag
    consistent = ((flags.eq('observed_pickups') & counts.gt(0)) |
                  (flags.eq('assumed_zero_source_complete') & counts.eq(0)) |
                  (flags.eq('missing_source_evidence') & counts.isna())).fillna(False)
    if not consistent.all():
        raise ValueError('quality_flag inconsistent with pickup_count')
    if hourly.duplicated(KEYS).any():
        raise ValueError('Duplicate service/zone/hour keys')
    # Sắp xếp trước shift; không cho lỗ hổng khiến trễ 24 dòng bị nhầm là 24 giờ.
    frame = hourly[KEYS + ['pickup_count','quality_flag']].copy()
    frame['target_hour'] = frame.target_hour.dt.tz_convert(TZ)
    frame = frame.sort_values(KEYS).reset_index(drop=True)
    utc = frame.target_hour.dt.tz_convert('UTC')
    if not utc.eq(utc.dt.floor('h')).all():
        raise ValueError('Timestamps must be aligned to the beginning of an hour')
    differences = frame.groupby(['service_type','zone_id'],observed=True).target_hour.diff().dropna()
    if not differences.eq(pd.Timedelta(hours=1)).all():
        raise ValueError('Hourly grid has gaps; repair at step 2, do not silently shift across gaps')
    # Các biến lịch đã biết ngay đầu giờ dự báo; không phải thông tin tương lai.
    frame['hour'] = frame.target_hour.dt.hour.astype('int8')
    frame['day_of_week'] = frame.target_hour.dt.dayofweek.astype('int8')  # Thứ Hai=0, Chủ nhật=6.
    frame['is_weekend'] = frame.day_of_week.ge(5).astype('int8')
    # Chuyển số đếm sang float để biểu diễn NaN ở các giờ chưa đủ lịch sử.
    # Không điền thiếu lịch sử bằng 0 vì 0 có nghĩa là không có lượt đón.
    frame['_history_count'] = frame.pickup_count.astype('float64')
    grouped = frame.groupby(['service_type','zone_id'],observed=True)['_history_count']
    for n in LAGS:
        frame[f'lag_{n}'] = grouped.shift(n)
    # Dịch trước rolling: tại t lấy y[t-24]...y[t-1], tuyệt đối không chứa y[t].
    # min_periods=24 yêu cầu đủ 24 số đếm, thiếu một giờ thì trung bình để NaN.
    frame['rolling_mean_24'] = grouped.transform(lambda s: s.shift(1).rolling(24,min_periods=24).mean())
    frame = frame.drop(columns='_history_count')
    frame['history_ready'] = frame[NUMERIC].notna().all(axis=1)
    # Đây là cờ chọn mẫu học/đánh giá, KHÔNG phải đặc trưng. Nhãn chưa biết vẫn
    # có thể dự báo nếu history_ready=True (ví dụ app chạy tại một giờ chưa kết thúc).
    frame['sample_usable'] = frame.history_ready & frame.pickup_count.notna()
    return frame


def exclusion_details(features):
    """Ghi rõ vì sao mẫu không dùng được, tách thiếu nhãn khỏi thiếu lịch sử."""
    excluded = features.loc[~features.sample_usable, KEYS+['pickup_count','quality_flag',
                                'history_ready','sample_usable']+NUMERIC].copy()
    excluded['exclusion_reason'] = 'missing_history'
    no_label = excluded.pickup_count.isna()
    excluded.loc[no_label & excluded.history_ready,'exclusion_reason'] = 'missing_target'
    excluded.loc[no_label & ~excluded.history_ready,'exclusion_reason'] = 'missing_history_and_target'
    # Parquet ghi index=False: chuẩn hóa index để đối chiếu đọc lại không báo
    # sai chỉ vì index còn là vị trí cũ trong bảng all.
    return excluded.reset_index(drop=True)


def create_feature_files(input_directory, output_directory):
    """Đọc hai bộ bước 3, đối chiếu danh sách vùng, ghi đặc trưng và schema chung."""
    source_dir, output_dir = Path(input_directory).resolve(), Path(output_directory).resolve()
    if source_dir == output_dir or source_dir.is_relative_to(output_dir) or output_dir.is_relative_to(source_dir):
        raise ValueError('Input/output directories must be separate')
    project = Path(__file__).resolve().parents[2]
    for name in ['data_yellow','data_green']:
        raw = (project/name).resolve()
        if output_dir == raw or output_dir.is_relative_to(raw) or raw.is_relative_to(output_dir):
            raise ValueError('Output must not overlap raw data')
    selection = json.loads((source_dir/'selected_zones.json').read_text(encoding='utf-8'))
    if selection.get('status') != 'completed':
        raise ValueError('Step 3 selection must be completed')
    if selection.get('timezone') != TZ or not isinstance(selection.get('services'),dict):
        raise ValueError('Step 3 timezone/service metadata is missing or inconsistent')
    prepared, summaries = [], []
    for service in ['yellow','green']:
        source = source_dir/f'{service}_selected_hourly.parquet'
        hourly = pd.read_parquet(source)
        # Kiểm tra metadata trước khi so tập hợp: set có thể che giấu mã bị lặp.
        info = selection['services'].get(service,{})
        ids = info.get('selected_zone_ids')
        if not isinstance(ids,list) or not ids or any(type(z) is not int or not 1<=z<=263 for z in ids) or len(ids)!=len(set(ids)):
            raise ValueError(f'Invalid frozen zone IDs: {service}')
        if info.get('selected_count') != len(ids) or info.get('selected_hourly_rows') != len(hourly):
            raise ValueError(f'Step 3 metadata row/zone counts mismatch: {service}')
        required_columns = set(KEYS+['pickup_count','quality_flag'])
        if not hourly.columns.is_unique or set(hourly.columns) != required_columns:
            raise ValueError(f'Step 3 hourly schema mismatch: {service}')
        if set(hourly.service_type.unique()) != {service} or set(hourly.zone_id.unique()) != set(ids):
            raise ValueError(f'Service/zone list differs from step 3: {service}')
        # Hàm chung kiểm tra kiểu, null, khóa, cờ và tính liên tục trước khi gọi .dt
        # trong kiểm tra phạm vi sáu tháng, tránh lỗi AttributeError khó hiểu.
        features = build_features(hourly)
        expected_grid = pd.date_range('2023-01-01','2023-07-01',inclusive='left',freq='h',tz=TZ)
        for zone, group in hourly.groupby('zone_id',observed=True):
            actual = pd.DatetimeIndex(group.target_hour.dt.tz_convert(TZ)).as_unit('ns').sort_values()
            if not actual.equals(expected_grid):
                raise ValueError(f'Six-month grid mismatch: {service}, {zone}')
        usable = features.loc[features.sample_usable].reset_index(drop=True)
        if usable.empty:
            raise ValueError(f'No samples have enough history: {service}')
        with source.open('rb') as stream:
            fingerprint = hashlib.file_digest(stream,'sha256').hexdigest()
        summaries.append(dict(service_type=service,input_rows=len(features),usable_rows=len(usable),
                              excluded_rows=len(features)-len(usable),zones=len(ids),
                              source_sha256=fingerprint,
                              per_month=usable.target_hour.dt.month.value_counts().sort_index().to_dict()))
        prepared.append((service,features,usable))
        print(f'{service}: {len(features):,} rows -> {len(usable):,} usable; {len(features)-len(usable):,} excluded',flush=True)
    # Chỉ ghi khi cả hai bộ đều hợp lệ. Bảng đầy đủ giữ lý do thiếu lịch sử;
    # bảng usable dùng chung cho F0/F_lag/F1 để so sánh trên cùng tập mẫu.
    output_dir.mkdir(parents=True,exist_ok=True)
    for service, features, usable in prepared:
        for name, table in [('features_all',features),('features_ready',usable)]:
            target = output_dir/f'{service}_{name}.parquet'
            table.to_parquet(target,index=False,compression='zstd')
            pd.testing.assert_frame_equal(pd.read_parquet(target),table)
        excluded = exclusion_details(features)
        excluded_path = output_dir/f'{service}_excluded_samples.parquet'
        excluded.to_parquet(excluded_path,index=False,compression='zstd')
        pd.testing.assert_frame_equal(pd.read_parquet(excluded_path),excluded)
        usable.head(5).to_csv(output_dir/f'{service}_example_rows.csv',index=False,encoding='utf-8-sig')
    schema = dict(status='completed',created_utc=datetime.now(timezone.utc).isoformat(),
                  target='pickup_count',target_interval='[target_hour, target_hour + 1 elapsed hour)',
                  timezone=TZ,keys=KEYS,categorical_features=CATEGORICAL,numeric_features=NUMERIC,
                  feature_groups=FEATURE_GROUPS,
                  forbidden_features=['pickup_count','quality_flag','history_ready','sample_usable','service_type','target_hour'],
                  lag_definition='lag_k = pickup_count k elapsed hours before target_hour; across DST not necessarily same local clock hour',
                  rolling_definition='mean of 24 complete elapsed hours before target_hour; shift(1) before rolling',
                  comparison_rule='F0, F_lag and F1 all use the same features_ready rows',
                  output_columns=list(prepared[0][1].columns),
                  exclusion_reasons=['missing_history','missing_target','missing_history_and_target'],
                  evaluation='rolling one-step; later observed hours can become history; no model fit in this step',
                  services=summaries)
    (output_dir/'feature_schema.json').write_text(json.dumps(schema,ensure_ascii=False,indent=2),encoding='utf-8')
    return schema


if __name__ == '__main__':
    shared = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument('--input',type=Path,default=shared/'03_Chon_khu_vuc/Ket_qua')
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'Ket_qua')
    args = parser.parse_args()
    create_feature_files(args.input,args.output)

# ============================================================================
# TỔNG KẾT — ĐẦU VÀO / ĐẦU RA / DÙNG TIẾP
# ============================================================================
# ĐẦU VÀO: selected_zones.json và hai file {service}_selected_hourly.parquet
# tại bước 3; bảng có service_type, zone_id, target_hour, pickup_count, quality_flag.
#
# ĐẦU RA trong 04_Tao_dac_trung/Ket_qua/:
# - {service}_features_all.parquet: giữ toàn bộ mẫu và lịch sử chưa đủ (NaN).
# - {service}_features_ready.parquet: các mẫu có đủ đặc trưng và nhãn, dùng để học.
# - {service}_excluded_samples.parquet: khóa, nhãn/cờ và lag/rolling để đối chiếu;
#   exclusion_reason ghi rõ thiếu lịch sử, thiếu nhãn hoặc thiếu cả hai.
# - {service}_example_rows.csv: 5 mẫu thật để xem và minh họa khi bảo vệ.
# - feature_schema.json: tên X, nhãn y, nhóm F0/F_lag/F1 và quy ước giờ/đánh giá.
# build_features trả DataFrame; create_feature_files ghi file và trả schema.
#
# DÙNG TIẾP: bước 5 đọc features_ready và schema để chia train/CV/validation/test,
# tạo encoder/scaler CHỈ fit trên train của mỗi fold. Bước này CHƯA chuẩn hóa thang đo.
# Bước 6 dùng các lag làm baseline và đánh giá trên cùng khóa mẫu.
# Ứng dụng dùng lại build_features: có thể thêm dòng giờ mục tiêu với pickup_count
# null và quality_flag=missing_source_evidence; lấy X khi history_ready=True.
# Không đưa y/cờ chất lượng/cờ chọn mẫu vào X. Không dự báo nhiều bước chỉ bằng
# việc đọc nhãn tương lai; các file này phục vụ đánh giá cuốn chiếu một bước.
