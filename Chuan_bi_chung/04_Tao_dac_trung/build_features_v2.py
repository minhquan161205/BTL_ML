"""BƯỚC 4 (PHIÊN BẢN V2 — ĐÃ DỌN SẠCH TOÀN BỘ 5 NHÓM NHIỄU/CỘNG TUYẾN): TẠO 21 ĐẶC TRƯNG CỐT LÕI.

Không ghi đè đầu ra V1 tại Ket_qua/. Đầu ra V2 được ghi riêng tại Ket_qua_v2/.
Đã loại bỏ triệt để 5 nhóm thuộc tính trùng lặp / đa cộng tuyến / dư thừa (18 cột):
1. Trùng lặp tuyệt đối: rolling_mean_1 (giống hệt 100% lag_1).
2. Cộng tuyến tĩnh theo vùng: borough, latitude, longitude (tổ hợp tuyến tính của zone_id one-hot).
3. Cộng tuyến/nhiễu thời tiết: weather_code, apparent_temperature, rain, wind_gusts_10m.
4. Cộng tuyến chu kỳ: hour_sin, hour_cos, dow_sin, dow_cos (tổ hợp tuyến tính của one-hot hour/day_of_week).
5. Dư thừa chuỗi thời gian ngắn hạn: lag_3, lag_6, lag_12 và rolling_mean_3, rolling_mean_6, rolling_mean_12.

Quy ước chống rò rỉ:
- Dòng target_hour = t có nhãn pickup_count trong [t, t + 1 giờ thực).
- Mọi biến lag_k và rolling_* đều dịch shift(1) trở về trước, tuyệt đối không chứa y[t].
- Đặc trưng thời tiết tại giờ t phản ánh điều kiện thời tiết ứng với khung giờ dự báo
  (giả định dự báo thời tiết ngắn hạn đã có ở đầu giờ t khi suy luận thực tế).

Chạy từ thư mục dự án:
    python Chuan_bi_chung/04_Tao_dac_trung/build_features_v2.py
"""
from pathlib import Path
import argparse
import hashlib
import json
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd

TZ = 'America/New_York'
KEYS = ['service_type', 'zone_id', 'target_hour']

# Lịch ngày nghỉ lễ NY nửa đầu năm 2023 (tính theo ngày địa phương America/New_York).
HOLIDAY_DATES_2023 = {
    pd.Timestamp('2023-01-01').date(),  # Sunday  - New Year's Day
    pd.Timestamp('2023-01-02').date(),  # Monday  - New Year's Day (Observed)
    pd.Timestamp('2023-01-16').date(),  # Monday  - Dr. Martin Luther King, Jr. Day
    pd.Timestamp('2023-02-12').date(),  # Sunday  - Lincoln's Birthday
    pd.Timestamp('2023-02-13').date(),  # Monday  - Lincoln's Birthday (Observed)
    pd.Timestamp('2023-02-20').date(),  # Monday  - Washington's Birthday (Observed)
    pd.Timestamp('2023-05-29').date(),  # Monday  - Memorial Day
    pd.Timestamp('2023-06-19').date(),  # Monday  - Juneteenth
}

# Khung giờ cao điểm các ngày làm việc (thứ 2–thứ 6, không phải ngày lễ): 7–9h sáng & 16–19h chiều.
RUSH_HOURS = {7, 8, 9, 16, 17, 18, 19}

LAGS = [1, 2, 24, 168]
ROLLING_MEANS = [24]

CATEGORICAL_BASE = [
    'zone_id', 'hour', 'day_of_week', 'is_weekend',
    'is_holiday', 'is_before_holiday', 'is_after_holiday', 'is_rush_hour',
]
WEATHER_CATEGORICAL = ['is_precipitation']
CATEGORICAL_V2 = CATEGORICAL_BASE + WEATHER_CATEGORICAL

LAG_NUMERIC = [f'lag_{k}' for k in LAGS]
ROLLING_NUMERIC = [f'rolling_mean_{w}' for w in ROLLING_MEANS] + ['rolling_std_24']
WEATHER_NUMERIC = [
    'temperature_2m', 'relative_humidity_2m',
    'precipitation', 'snowfall',
    'wind_speed_10m', 'cloud_cover',
]

NUMERIC_V2 = LAG_NUMERIC + ROLLING_NUMERIC + WEATHER_NUMERIC

F0_V2 = CATEGORICAL_BASE
F_LAG_V2 = F0_V2 + LAG_NUMERIC
F_TS_V2 = F_LAG_V2 + ROLLING_NUMERIC
F2_ALL = CATEGORICAL_V2 + NUMERIC_V2

REMOVED_NOISY_FEATURES = {
    'rolling_mean_1': '(1) Exact duplicate of lag_1',
    'borough': '(2) Static spatial attribute collinear with zone_id one-hot',
    'latitude': '(2) Static coordinate collinear with zone_id one-hot',
    'longitude': '(2) Static coordinate collinear with zone_id one-hot',
    'weather_code': '(3) Sparse WMO code causing unseen categories across CV folds and higher CV MAE',
    'apparent_temperature': '(3) Strongly collinear with temperature_2m',
    'rain': '(3) Strongly collinear with precipitation (and snowfall)',
    'wind_gusts_10m': '(3) Strongly collinear with wind_speed_10m',
    'hour_sin': '(4) Exact linear combination of 24 hour one-hot columns',
    'hour_cos': '(4) Exact linear combination of 24 hour one-hot columns',
    'dow_sin': '(4) Exact linear combination of 7 day_of_week one-hot columns',
    'dow_cos': '(4) Exact linear combination of 7 day_of_week one-hot columns',
    'lag_3': '(5) Short-term lag redundant with lag_1/lag_2/rolling_mean_24',
    'lag_6': '(5) Short-term lag redundant with lag_1/lag_2/rolling_mean_24',
    'lag_12': '(5) Short-term lag redundant with lag_1/lag_2/rolling_mean_24',
    'rolling_mean_3': '(5) Short-term rolling mean redundant with lag_1/lag_2/rolling_mean_24',
    'rolling_mean_6': '(5) Short-term rolling mean redundant with lag_1/lag_2/rolling_mean_24',
    'rolling_mean_12': '(5) Short-term rolling mean redundant with lag_1/lag_2/rolling_mean_24',
}

FEATURE_GROUPS_V2 = {
    'F0_v2': F0_V2,
    'F_lag_v2': F_LAG_V2,
    'F_ts_v2': F_TS_V2,
    'F2': F2_ALL,
}

# Bảo tồn thứ tự các cột tương thích V1 ở phần đầu, bổ sung các cột mới phía sau.
V1_PRESERVED_ORDER = [
    'service_type', 'zone_id', 'target_hour', 'pickup_count', 'quality_flag',
    'hour', 'day_of_week', 'is_weekend',
    'lag_1', 'lag_2', 'lag_24', 'lag_168', 'rolling_mean_24',
]
NEW_FEATURE_COLUMNS = [
    c for c in (CATEGORICAL_V2 + NUMERIC_V2)
    if c not in V1_PRESERVED_ORDER
]
OUTPUT_COLUMNS_V2 = V1_PRESERVED_ORDER + NEW_FEATURE_COLUMNS + ['history_ready', 'sample_usable']


def reconstruct_hourly_from_v1_splits(split_ket_qua_dir, service):
    """Khôi phục đầy đủ bảng 4.343 giờ (2023-01-01 -> 2023-06-30) từ các tập V1 bước 5.

    Dùng khi không có file intermediate bước 3 trên đĩa. Phần 168 giờ đầu (01/01–07/01)
    được phục hồi chính xác tuyệt đối từ cột lag_168 của tuần 08/01–14/01.
    """
    svc_dir = Path(split_ket_qua_dir) / service.capitalize()
    parts = [
        pd.read_parquet(svc_dir / '01_Train' / f'{service}_train.parquet'),
        pd.read_parquet(svc_dir / '02_Validation' / f'{service}_validation.parquet'),
        pd.read_parquet(svc_dir / '03_Test' / f'{service}_test.parquet'),
    ]
    ready = pd.concat(parts, ignore_index=True).sort_values(['zone_id', 'target_hour']).reset_index(drop=True)

    # Trích 168 giờ đầu từ lag_168 của các dòng có target_hour trong 7 ngày đầu tiên (08/01..14/01).
    utc_hour = ready['target_hour'].dt.tz_convert('UTC')
    cutoff_utc = pd.Timestamp('2023-01-08 00:00:00', tz=TZ).tz_convert('UTC') + pd.Timedelta(hours=168)
    first_week = ready.loc[utc_hour < cutoff_utc].copy()
    first_week['target_hour'] = (first_week['target_hour'].dt.tz_convert('UTC') - pd.Timedelta(hours=168)).dt.tz_convert(TZ)
    first_week['pickup_count'] = first_week['lag_168'].round().astype('Int64')
    first_week['quality_flag'] = np.where(
        first_week['pickup_count'] > 0, 'observed_pickups', 'assumed_zero_source_complete'
    )

    head = first_week[['service_type', 'zone_id', 'target_hour', 'pickup_count', 'quality_flag']]
    tail = ready[['service_type', 'zone_id', 'target_hour', 'pickup_count', 'quality_flag']].copy()
    tail['target_hour'] = tail['target_hour'].dt.tz_convert(TZ)

    full = pd.concat([head, tail], ignore_index=True).sort_values(KEYS).reset_index(drop=True)
    expected_grid = pd.date_range('2023-01-01', '2023-07-01', inclusive='left', freq='h', tz=TZ)
    for zone, grp in full.groupby('zone_id', observed=True):
        actual = pd.DatetimeIndex(grp['target_hour'].dt.tz_convert(TZ)).as_unit('ns').sort_values()
        if not actual.equals(expected_grid):
            raise ValueError(f'Reconstructed grid mismatch for {service} zone {zone}')

    return full, ready


def load_geo_and_weather(project_root):
    """Đọc và kiểm tra tính nhất quán của bảng tọa độ vùng và thời tiết theo giờ."""
    coords_path = Path(project_root) / 'nyc_taxi_zone_coordinates.csv'
    weather_path = Path(project_root) / 'nyc_zone_weather_2023.csv'
    if not coords_path.is_file() or not weather_path.is_file():
        # F2 no longer uses coordinates as inputs. A separately identified exact
        # weather snapshot can reproduce the21 columns without inventing CSVs.
        packaged = Path(project_root) / 'Chuan_bi_chung/04_Tao_dac_trung/Nguon_F2'
        snapshot, receipt = packaged / 'weather_snapshot.parquet', packaged / 'manifest.json'
        if not snapshot.is_file() or not receipt.is_file():
            raise FileNotFoundError('Missing original F2 CSVs and packaged Nguon_F2 snapshot. Run scripts/recover_f2_snapshot.py when original F2 tables are available.')
        meta = json.loads(receipt.read_text(encoding='utf8'))
        if meta['kind'] != 'derived_exact_feature_snapshot' or hashlib.sha256(snapshot.read_bytes()).hexdigest() != meta['sha256']:
            raise ValueError('F2 snapshot provenance/hash mismatch')
        weather = pd.read_parquet(snapshot)
        required = ['zone_id', 'target_hour_utc'] + WEATHER_NUMERIC
        if not set(required).issubset(weather) or weather[required].isna().any().any() or weather.duplicated(['zone_id','target_hour_utc']).any():
            raise ValueError('Incomplete F2 weather snapshot')
        weather['target_hour_utc'] = pd.to_datetime(weather['target_hour_utc'], utc=True)
        print('F2 uses derived exact weather snapshot; original CSVs remain unavailable; same-hour weather availability is still an assumption.', flush=True)
        return None, weather, None, snapshot

    coords = pd.read_csv(coords_path)
    if not {'LocationID', 'borough', 'latitude', 'longitude'}.issubset(coords.columns):
        raise ValueError('Invalid coordinate schema')
    coords = coords[['LocationID', 'borough', 'latitude', 'longitude']].rename(
        columns={'LocationID': 'zone_id', 'latitude': 'coord_lat', 'longitude': 'coord_lon'}
    )
    coords['zone_id'] = coords['zone_id'].astype('int16')

    weather = pd.read_csv(weather_path)
    req_w = {'zone_id', 'target_hour_utc'} | set(WEATHER_NUMERIC) | {'latitude', 'longitude'}
    if not req_w.issubset(weather.columns):
        raise ValueError('Invalid weather CSV schema')
    if weather[list(req_w)].isna().any().any():
        raise ValueError('Weather CSV contains missing values')

    weather['zone_id'] = weather['zone_id'].astype('int16')
    weather['target_hour_utc'] = pd.to_datetime(weather['target_hour_utc'], utc=True)
    if weather.duplicated(['zone_id', 'target_hour_utc']).any():
        raise ValueError('Duplicate (zone_id, target_hour_utc) in weather CSV')

    return coords, weather, coords_path, weather_path


def build_features_v2(hourly, coords, weather):
    """Tạo toàn bộ đặc trưng V2 cho bảng vùng-giờ liên tục, đảm bảo không rò rỉ tương lai."""
    frame = hourly[KEYS + ['pickup_count', 'quality_flag']].copy()
    frame['target_hour'] = frame['target_hour'].dt.tz_convert(TZ)
    frame['zone_id'] = frame['zone_id'].astype('int16')
    frame = frame.sort_values(KEYS).reset_index(drop=True)

    # Kiểm tra lưới liên tục 1 giờ thực trên từng (service_type, zone_id).
    diffs = frame.groupby(['service_type', 'zone_id'], observed=True)['target_hour'].diff().dropna()
    if not diffs.eq(pd.Timedelta(hours=1)).all():
        raise ValueError('Hourly grid has gaps; cannot compute lags across gaps')

    # 1. Đặc trưng lịch & ngày lễ theo giờ địa phương New York.
    local_dt = frame['target_hour']
    local_dates = pd.Series(local_dt.dt.date, index=frame.index)
    frame['hour'] = local_dt.dt.hour.astype('int8')
    frame['day_of_week'] = local_dt.dt.dayofweek.astype('int8')
    frame['is_weekend'] = frame['day_of_week'].ge(5).astype('int8')

    frame['is_holiday'] = local_dates.isin(HOLIDAY_DATES_2023).astype('int8')
    frame['is_before_holiday'] = local_dates.map(lambda d: (d + timedelta(days=1)) in HOLIDAY_DATES_2023).astype('int8')
    frame['is_after_holiday'] = local_dates.map(lambda d: (d - timedelta(days=1)) in HOLIDAY_DATES_2023).astype('int8')
    frame['is_rush_hour'] = (
        (frame['day_of_week'] < 5)
        & (frame['is_holiday'] == 0)
        & (frame['hour'].isin(RUSH_HOURS))
    ).astype('int8')

    # 2. Các đặc trưng lag và rolling lịch sử (chỉ dùng quá khứ <= t-1; đã bỏ lag/rolling ngắn hạn dư thừa).
    frame['_hist'] = frame['pickup_count'].astype('float64')
    grouped = frame.groupby(['service_type', 'zone_id'], observed=True)['_hist']
    for k in LAGS:
        frame[f'lag_{k}'] = grouped.shift(k)

    shifted = grouped.shift(1)
    for w in ROLLING_MEANS:
        frame[f'rolling_mean_{w}'] = shifted.groupby(
            [frame['service_type'], frame['zone_id']], observed=True
        ).transform(lambda s: s.rolling(w, min_periods=w).mean())

    frame['rolling_std_24'] = shifted.groupby(
        [frame['service_type'], frame['zone_id']], observed=True
    ).transform(lambda s: s.rolling(24, min_periods=24).std(ddof=1))

    frame = frame.drop(columns=['_hist'])

    # 4. Ghép thời tiết lõi theo giờ (khớp theo UTC để tránh mơ hồ DST) và kiểm chứng tọa độ vùng.
    frame['target_hour_utc'] = frame['target_hour'].dt.tz_convert('UTC')
    weather_cols = ['zone_id', 'target_hour_utc'] + WEATHER_NUMERIC
    if coords is not None:
        weather_cols += ['latitude','longitude']
        frame = frame.merge(coords[['zone_id', 'coord_lat', 'coord_lon']], on='zone_id', how='left', validate='many_to_one')
    frame = frame.merge(weather[weather_cols], on=['zone_id', 'target_hour_utc'], how='left', validate='one_to_one')

    if coords is not None and frame['coord_lat'].isna().any():
        raise ValueError('Missing coordinate match for some zone_id')
    if frame[WEATHER_NUMERIC].isna().any().any():
        raise ValueError('Missing weather match for some (zone_id, target_hour)')
    if coords is not None and (not np.allclose(frame['latitude'], frame['coord_lat'], atol=1e-6) or not np.allclose(frame['longitude'], frame['coord_lon'], atol=1e-6)):
        raise ValueError('Coordinate mismatch between coordinates CSV and weather CSV')

    frame = frame.drop(columns=['target_hour_utc', 'coord_lat', 'coord_lon', 'latitude', 'longitude'], errors='ignore')
    frame['is_precipitation'] = (frame['precipitation'] > 0).astype('int8')

    all_features = CATEGORICAL_V2 + NUMERIC_V2
    frame['history_ready'] = frame[all_features].notna().all(axis=1)
    frame['sample_usable'] = frame['history_ready'] & frame['pickup_count'].notna()

    return frame[OUTPUT_COLUMNS_V2].copy()


def run_build_v2(project_root, output_dir, v1_split_dir=None, step3_dir=None):
    project_root = Path(project_root).resolve()
    output_dir = Path(output_dir).resolve()
    v1_split_dir = Path(v1_split_dir).resolve() if v1_split_dir else project_root / 'Chuan_bi_chung/05_Chia_tap_va_tien_xu_ly/Ket_qua'
    step3_dir = Path(step3_dir).resolve() if step3_dir else project_root / 'Chuan_bi_chung/03_Chon_khu_vuc/Ket_qua'

    coords, weather, coords_path, weather_path = load_geo_and_weather(project_root)

    summaries = []
    prepared = []
    for service in ('yellow', 'green'):
        step3_file = step3_dir / f'{service}_selected_hourly.parquet'
        v1_ready = None
        if step3_file.is_file():
            hourly = pd.read_parquet(step3_file)
            source_mode = f'step3:{step3_file.name}'
        else:
            hourly, v1_ready = reconstruct_hourly_from_v1_splits(v1_split_dir, service)
            source_mode = 'reconstructed_from_v1_splits'

        features_all = build_features_v2(hourly, coords, weather)
        usable = features_all.loc[features_all['sample_usable']].reset_index(drop=True)

        # Kiểm chứng khớp tuyệt đối các cột chung với tập V1 gốc.
        if v1_ready is not None:
            v1_cmp = v1_ready.sort_values(KEYS).reset_index(drop=True)
            v2_cmp = usable.sort_values(KEYS).reset_index(drop=True)
            assert len(v1_cmp) == len(v2_cmp), f'Row count mismatch for {service}'
            for col in ['service_type', 'zone_id', 'pickup_count', 'hour', 'day_of_week', 'is_weekend']:
                assert (v1_cmp[col].to_numpy() == v2_cmp[col].to_numpy()).all(), f'Mismatch on {col}'
            for col in ['lag_1', 'lag_2', 'lag_24', 'lag_168', 'rolling_mean_24']:
                np.testing.assert_allclose(v1_cmp[col].to_numpy(dtype=float), v2_cmp[col].to_numpy(dtype=float), rtol=0, atol=1e-12)

        summaries.append({
            'service_type': service,
            'source_mode': source_mode,
            'input_rows': len(features_all),
            'usable_rows': len(usable),
            'excluded_rows': len(features_all) - len(usable),
            'zones': int(usable['zone_id'].nunique()),
            'per_month': usable['target_hour'].dt.month.value_counts().sort_index().to_dict(),
        })
        prepared.append((service, features_all, usable))
        print(f'[V2 Features] {service}: {len(features_all):,} rows -> {len(usable):,} usable; columns={len(usable.columns)}', flush=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    for service, features_all, usable in prepared:
        for suffix, tbl in [('features_all_v2', features_all), ('features_ready_v2', usable)]:
            target = output_dir / f'{service}_{suffix}.parquet'
            tbl.to_parquet(target, index=False, compression='zstd')
        usable.head(5).to_csv(output_dir / f'{service}_example_rows_v2.csv', index=False, encoding='utf-8-sig')

    schema = {
        'version': 'v2',
        'status': 'completed',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'target': 'pickup_count',
        'target_interval': '[target_hour, target_hour + 1 elapsed hour)',
        'timezone': TZ,
        'keys': KEYS,
        'categorical_features': CATEGORICAL_V2,
        'numeric_features': NUMERIC_V2,
        'feature_groups': FEATURE_GROUPS_V2,
        'removed_noisy_features': REMOVED_NOISY_FEATURES,
        'forbidden_features': ['pickup_count', 'quality_flag', 'history_ready', 'sample_usable', 'service_type', 'target_hour'],
        'holiday_dates_2023': sorted(d.isoformat() for d in HOLIDAY_DATES_2023),
        'rush_hours_weekday_non_holiday': sorted(RUSH_HOURS),
        'lag_definition': 'lag_k (k in {1,2,24,168}) = pickup_count k elapsed hours before target_hour',
        'rolling_definition': 'rolling_mean_24 and rolling_std_24 computed on shift(1) series (strictly past <= t-1)',
        'weather_note': 'User-confirmed historical aggregated weather and rainfall at target hour, aligned by UTC. Retrospective conditional evaluation with realized weather; not forecasts issued before the taxi forecast origin.',
        'external_sources': {
            'coordinates_csv': str(coords_path.name) if coords_path else None,
            'coordinates_sha256': hashlib.sha256(coords_path.read_bytes()).hexdigest() if coords_path else None,
            'weather_csv': str(weather_path.name),
            'weather_sha256': hashlib.sha256(weather_path.read_bytes()).hexdigest(),
            'weather_source_kind': 'original_csv' if coords_path else 'derived_exact_feature_snapshot',
        },
        'output_columns': OUTPUT_COLUMNS_V2,
        'services': summaries,
    }
    (output_dir / 'feature_schema_v2.json').write_text(json.dumps(schema, ensure_ascii=False, indent=2), encoding='utf-8')
    return schema


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=root)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent / 'Ket_qua_v2')
    args = parser.parse_args()
    run_build_v2(args.root, args.output)
