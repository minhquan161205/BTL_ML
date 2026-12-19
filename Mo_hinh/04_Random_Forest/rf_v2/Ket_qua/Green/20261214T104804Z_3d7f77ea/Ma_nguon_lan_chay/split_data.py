"""BƯỚC 5A: CHIA RIÊNG TRAIN / VALIDATION / TEST VÀ BA FOLD CV THEO THỜI GIAN.

Không shuffle, không fit mô hình hoặc scaler. Mỗi file là một tập của một
dịch vụ, có đủ khóa, X, y và cờ để truy vết. Chỉ lấy cột X bằng feature_schema.
Chạy: python Chuan_bi_chung/05_Chia_tap_va_tien_xu_ly/split_data.py
"""
from pathlib import Path
import argparse
import json
import hashlib
from importlib.metadata import version
from datetime import datetime, timezone
import numpy as np
import pandas as pd

TZ='America/New_York'
KEYS=['service_type','zone_id','target_hour']
PARTITIONS=[('train','01_Train','2023-01-01','2023-05-01'),
            ('validation','02_Validation','2023-05-01','2023-06-01'),
            ('test','03_Test','2023-06-01','2023-07-01')]
FOLDS=[('Fold_1','2023-02-01','2023-03-01'),
       ('Fold_2','2023-03-01','2023-04-01'),
       ('Fold_3','2023-04-01','2023-05-01')]
CATEGORICAL=['zone_id','hour','day_of_week','is_weekend']
NUMERIC=['lag_1','lag_2','lag_24','lag_168','rolling_mean_24']
OUTPUT_COLUMNS=KEYS+['pickup_count','quality_flag']+CATEGORICAL[1:]+NUMERIC+['history_ready','sample_usable']


def stamp(value):
    """Mốc lịch được hiểu theo New York, không dùng mốc UTC ngầm định."""
    return pd.Timestamp(value,tz=TZ)


def validate_schema(schema):
    """Ngăn nhãn/cờ quản lý bị đưa vào X và giữ đúng nhóm đặc trưng bước 4."""
    if schema.get('status')!='completed' or schema.get('timezone')!=TZ or schema.get('target')!='pickup_count':
        raise ValueError('Feature schema is incomplete or incompatible')
    cat=schema.get('categorical_features',[]); num=schema.get('numeric_features',[])
    groups=schema.get('feature_groups',{})
    if cat!=CATEGORICAL or num!=NUMERIC or groups.get('F1')!=cat+num:
        raise ValueError('Feature definitions differ from step 4')
    if groups.get('F0')!=cat or groups.get('F_lag')!=cat+num[:-1]:
        raise ValueError('Feature groups are inconsistent')
    forbidden=set(schema.get('forbidden_features',[])) | {'pickup_count','quality_flag','history_ready','sample_usable','target_hour','service_type'}
    if set(cat+num) & forbidden:
        raise ValueError('Target or metadata present in X')
    if schema.get('keys')!=KEYS or schema.get('output_columns')!=OUTPUT_COLUMNS:
        raise ValueError('Output column contract differs from step 4')


def validate_frame(frame, schema, service=None, ids=None):
    """Chỉ nhận các mẫu đủ lịch sử/nhãn; không loại thêm để các mô hình cùng mẫu."""
    validate_schema(schema)
    if not frame.columns.is_unique or set(frame.columns)!=set(schema['output_columns']):
        raise ValueError('features_ready columns differ from declared schema')
    if frame.empty or not isinstance(frame.target_hour.dtype,pd.DatetimeTZDtype):
        raise ValueError('Empty data or timestamps without timezone')
    if frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
        raise ValueError('Missing or duplicate sample keys')
    if not frame.service_type.isin(['yellow','green']).all():
        raise ValueError('Unknown service type')
    zones=frame.zone_id
    if not pd.api.types.is_numeric_dtype(zones) or pd.api.types.is_bool_dtype(zones) or pd.api.types.is_complex_dtype(zones) or not (zones.between(1,263) & zones.eq(zones.round())).all():
        raise ValueError('Invalid integer zone codes')
    if service is not None and set(frame.service_type.unique())!={service}:
        raise ValueError('Service mismatch')
    if ids is not None and set(frame.zone_id.unique())!=set(ids):
        raise ValueError('Frozen zone list mismatch')
    for column in ['history_ready','sample_usable']:
        # .all() trên BooleanDtype có thể bỏ qua NA; phải kiểm tra null riêng.
        if not pd.api.types.is_bool_dtype(frame[column]) or frame[column].isna().any() or not frame[column].all():
            raise ValueError('Input contains samples not ready for learning')
    for column in schema['feature_groups']['F1']+['pickup_count']:
        if not pd.api.types.is_numeric_dtype(frame[column]) or pd.api.types.is_bool_dtype(frame[column]) or pd.api.types.is_complex_dtype(frame[column]):
            raise ValueError(f'Feature/target must be real numeric: {column}')
    try:
        values=frame[schema['feature_groups']['F1']+['pickup_count']].to_numpy(dtype=float)
    except (ValueError,TypeError) as exc:
        raise ValueError('Non-numeric feature or target') from exc
    if not np.isfinite(values).all() or (values<0).any():
        raise ValueError('Missing/nonfinite/negative feature or target')
    if frame.pickup_count.ne(frame.pickup_count.round()).any():
        raise ValueError('Target must be an integer count')
    local=frame.target_hour.dt.tz_convert(TZ)
    if not local.ge(stamp('2023-01-01')).all() or not local.lt(stamp('2023-07-01')).all():
        raise ValueError('Samples outside project period')
    if not local.eq(local.dt.floor('h')).all():
        raise ValueError('Samples not aligned to hourly grid')
    # Bước 5 không tạo lại đặc trưng, nhưng chặn dữ liệu hỏng/lệch kể từ bước 4.
    if not frame.hour.eq(local.dt.hour).all() or not frame.day_of_week.eq(local.dt.dayofweek).all() or not frame.is_weekend.eq(local.dt.dayofweek.ge(5).astype(int)).all():
        raise ValueError('Calendar features inconsistent with target_hour')
    valid_quality=((frame.quality_flag.eq('observed_pickups') & frame.pickup_count.gt(0)) |
                   (frame.quality_flag.eq('assumed_zero_source_complete') & frame.pickup_count.eq(0))).fillna(False)
    if not valid_quality.all():
        raise ValueError('Quality flags inconsistent with ready target labels')


def select_period(frame, start, end):
    """Khoảng [start,end), sắp theo giờ rồi vùng để các vùng cùng giờ đi cùng nhau."""
    return frame.loc[frame.target_hour.ge(stamp(start)) & frame.target_hour.lt(stamp(end))].sort_values(
        ['target_hour','zone_id']).reset_index(drop=True)


def get_cv_indices(train_frame):
    """Trả (vị trí train,vị trí val) cho sklearn, chỉ tính trên file TRAIN.

    Phải truyền chính bảng dùng tạo X_train/y_train, không đổi thứ tự sau đó.
    Không dùng TimeSeriesSplit chia theo số dòng vì có nhiều vùng cùng một giờ.
    """
    if not set(KEYS).issubset(train_frame.columns) or train_frame.empty or not isinstance(train_frame.target_hour.dtype,pd.DatetimeTZDtype):
        raise ValueError('CV requires nonempty timezone-aware training data')
    t=train_frame.target_hour
    if t.isna().any() or not t.ge(stamp('2023-01-01')).all() or not t.lt(stamp('2023-05-01')).all():
        raise ValueError('CV must not include validation May or test June')
    if train_frame[KEYS].isna().any().any() or train_frame.service_type.nunique()!=1 or train_frame.duplicated(KEYS).any():
        raise ValueError('CV requires unique non-null keys for one service')
    # Các vùng phải có cùng các giờ, không chấp nhận một vùng thiếu riêng một mẫu.
    if not train_frame.groupby('target_hour').size().eq(train_frame.zone_id.nunique()).all():
        raise ValueError('CV sample grid incomplete across zones')
    result=[]
    for name,cutoff,end in FOLDS:
        a=np.flatnonzero(t.lt(stamp(cutoff)).to_numpy())
        b=np.flatnonzero((t.ge(stamp(cutoff)) & t.lt(stamp(end))).to_numpy())
        if not len(a) or not len(b):
            raise ValueError(f'Empty CV side: {name}')
        if not t.iloc[a].max()<t.iloc[b].min():
            raise ValueError('CV temporal ordering violated')
        result.append((a,b))
    return result


def load_split(file_path, feature_group='F1', schema_path=None):
    """Đọc MỘT tập; trả X, y, khóa. Không fit và không biến đổi thứ tự mẫu."""
    path=Path(file_path)
    schema_path=Path(schema_path) if schema_path else Path(__file__).resolve().parent/'Ket_qua/feature_schema.json'
    schema=json.loads(schema_path.read_text(encoding='utf-8'))
    frame=pd.read_parquet(path)
    validate_frame(frame,schema)
    if frame.service_type.nunique()!=1:
        raise ValueError('A split must contain exactly one service')
    if feature_group not in schema['feature_groups']:
        raise ValueError('Unknown feature group')
    columns=schema['feature_groups'][feature_group]
    return frame[columns].copy(),frame['pickup_count'].copy(),frame[KEYS].copy()


def split_files(input_directory, output_directory, selection_path=None):
    """Kiểm tra hai bộ trước, sau đó ghi mỗi tập vào đúng file/thư mục riêng."""
    source,output=Path(input_directory).resolve(),Path(output_directory).resolve()
    if source==output or source.is_relative_to(output) or output.is_relative_to(source):
        raise ValueError('Input/output must be separate')
    project=Path(__file__).resolve().parents[2]
    for name in ['data_yellow','data_green']:
        raw=(project/name).resolve()
        if output==raw or output.is_relative_to(raw) or raw.is_relative_to(output):
            raise ValueError('Output overlaps raw data')
    schema=json.loads((source/'feature_schema.json').read_text(encoding='utf-8'))
    validate_schema(schema)
    selection_path=Path(selection_path) if selection_path else Path(__file__).resolve().parents[1]/'03_Chon_khu_vuc/Ket_qua/selected_zones.json'
    selection=json.loads(selection_path.read_text(encoding='utf-8'))
    if selection.get('status')!='completed' or selection.get('timezone')!=TZ:
        raise ValueError('Step 3 incomplete')
    pending=[]; summary=[]; sources={}
    for service in ['yellow','green']:
        path=source/f'{service}_features_ready.parquet'
        frame=pd.read_parquet(path)
        zone_info=selection.get('services',{}).get(service,{})
        ids=zone_info.get('selected_zone_ids')
        if not isinstance(ids,list) or not ids or any(type(z) is not int or not 1<=z<=263 for z in ids) or len(set(ids))!=len(ids) or zone_info.get('selected_count')!=len(ids):
            raise ValueError(f'Invalid frozen zone metadata: {service}')
        validate_frame(frame,schema,service,ids)
        info=[r for r in schema.get('services',[]) if r.get('service_type')==service]
        if len(info)!=1 or info[0].get('usable_rows')!=len(frame) or info[0].get('zones')!=len(ids):
            raise ValueError(f'Step 4 sample metadata inconsistent: {service}')
        # Mỗi giờ phải có đầy đủ danh sách vùng; các vùng không bị chia khác tập.
        expected_times=pd.date_range(stamp('2023-01-01')+pd.Timedelta(hours=168),stamp('2023-07-01'),freq='h',inclusive='left')
        for zone,group in frame.groupby('zone_id',observed=True):
            actual=pd.DatetimeIndex(group.target_hour.dt.tz_convert(TZ)).as_unit('ns').sort_values()
            if not actual.equals(expected_times):
                raise ValueError(f'Ready hourly grid differs from step 4: {service}/{zone}')
        with path.open('rb') as stream:
            sources[service]=hashlib.file_digest(stream,'sha256').hexdigest()
        parts={}
        for split,folder,start,end in PARTITIONS:
            table=select_period(frame,start,end)
            if table.empty: raise ValueError(f'Empty {service}/{split}')
            parts[split]=table
            relative=Path(service.capitalize())/folder/f'{service}_{split}.parquet'
            pending.append((relative,table))
            summary.append(dict(service=service,kind='main',split=split,file=relative.as_posix(),
                                rows=len(table),zones=table.zone_id.nunique(),hours=table.target_hour.nunique(),
                                min_hour=str(table.target_hour.min()),max_hour=str(table.target_hour.max())))
        merged=pd.concat(parts.values(),ignore_index=True).sort_values(KEYS).reset_index(drop=True)
        pd.testing.assert_frame_equal(merged,frame.sort_values(KEYS).reset_index(drop=True))
        train=parts['train']
        for (name,cutoff,end),(a,b) in zip(FOLDS,get_cv_indices(train)):
            for side,indices in [('train',a),('validation',b)]:
                table=train.iloc[indices].reset_index(drop=True)
                relative=Path(service.capitalize())/'04_CV'/name/f'{service}_{name.lower()}_{side}.parquet'
                pending.append((relative,table))
                summary.append(dict(service=service,kind='cv',split=f'{name}_{side}',file=relative.as_posix(),
                                    rows=len(table),zones=table.zone_id.nunique(),hours=table.target_hour.nunique(),
                                    min_hour=str(table.target_hour.min()),max_hour=str(table.target_hour.max())))
    # Không tạo tập trộn Yellow/Green. Không lưu ma trận đã scale chung cả train
    # vì dùng ma trận đó cho CV sẽ làm lộ thống kê của tháng xác thực nội bộ.
    output.mkdir(parents=True,exist_ok=True)
    for relative,table in pending:
        target=output/relative; target.parent.mkdir(parents=True,exist_ok=True)
        table.to_parquet(target,index=False,compression='zstd')
        pd.testing.assert_frame_equal(pd.read_parquet(target),table)
    # Hướng dẫn từng thư mục được sinh từ chính bảng manifest, tránh README cũ
    # còn số mẫu/ngày tháng sai nếu tái chạy trên nguồn đã thay đổi.
    for folder in sorted({Path(r['file']).parent for r in summary}):
        records=[r for r in summary if Path(r['file']).parent==folder]
        notes=['# '+folder.as_posix(),'','Các file tại thư mục này:','']
        for record in records:
            notes.append(f"- {Path(record['file']).name}: {record['rows']:,} mẫu; {record['zones']} vùng; {record['min_hour']} đến {record['max_hour']}.")
        notes+=['','Dùng load_split để lấy X/y/khóa; không shuffle riêng X hoặc y.',
                'Không fit encoder/scaler trên validation/test. Train được tái sử dụng qua các fold CV có chủ đích.']
        (output/folder/'README.md').write_text('\n'.join(notes)+'\n',encoding='utf-8')
    (output/'feature_schema.json').write_text(json.dumps(schema,ensure_ascii=False,indent=2),encoding='utf-8')
    (output/'selected_zones.json').write_text(json.dumps(selection,ensure_ascii=False,indent=2),encoding='utf-8')
    preprocessing_config=dict(status='unfitted_factory_ready',
        factories='preprocessing.py: make_preprocessor / make_model_pipeline',
        fit_policy='Fit only training data in each CV fold; never fit validation/test.',
        categorical='OneHotEncoder(handle_unknown=ignore, sparse_output=False, drop=None)',
        linear_numeric='StandardScaler',tree_numeric='passthrough',
        feature_counts_before_encoding={'F0':4,'F_lag':8,'F1':9},
        environment_verified={name:version(name) for name in ['pandas','numpy','pyarrow','scikit-learn']},
        fitted_preprocessors_saved=False,project_estimators_trained=False)
    (output/'preprocessing_config.json').write_text(json.dumps(preprocessing_config,ensure_ascii=False,indent=2),encoding='utf-8')
    pd.DataFrame(summary).to_csv(output/'danh_sach_cac_tap.csv',index=False,encoding='utf-8-sig')
    manifest=dict(status='completed',created_utc=datetime.now(timezone.utc).isoformat(),timezone=TZ,
                  source_sha256=sources,main_partitions=PARTITIONS,cv_folds=FOLDS,
                  preprocessing='Unfitted factories in preprocessing.py; fit only inside train/fold pipeline.',
                  refit_policy='Optional Jan-May refit only after model selection; do not overwrite original Jan-Apr train or reuse for CV.',
                  datasets=summary)
    (output/'split_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(pd.DataFrame(summary)[['service','kind','split','rows','file']].to_string(index=False),flush=True)
    return manifest


if __name__=='__main__':
    shared=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',type=Path,default=shared/'04_Tao_dac_trung/Ket_qua')
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'Ket_qua')
    parser.add_argument('--selection',type=Path,default=None,help='Optional explicit frozen zone JSON from step 3')
    args=parser.parse_args(); split_files(args.input,args.output,args.selection)

# ĐẦU VÀO: yellow/green_features_ready.parquet + feature_schema.json bước 4;
# danh sách vùng cố định bước 3. Mỗi mẫu phải đủ 9 đặc trưng và nhãn.
# ĐẦU RA tại Ket_qua/Yellow và Ket_qua/Green:
# - 01_Train/{service}_train.parquet: tháng 1–4.
# - 02_Validation/{service}_validation.parquet: tháng 5.
# - 03_Test/{service}_test.parquet: tháng 6, không dùng chọn tham số.
# - 04_CV/Fold_1..3/: mỗi fold có file train và validation riêng; không có test.
# - feature_schema.json, danh_sach_cac_tap.csv, split_manifest.json ở Ket_qua/.
# - selected_zones.json và preprocessing_config.json: bản ghi vùng/cấu hình;
#   README từng thư mục được sinh lại từ manifest, không cần cập nhật thủ công.
# Mỗi Parquet giữ đủ cột để truy vết, không có tập train/validation/test trộn chung.
# DÙNG TIẾP: load_split tách X/y/khóa; preprocessing.py tạo pipeline chưa fit;
# get_cv_indices(train_frame) dùng khi CV. Bước 6 chấm baseline theo đúng file tập.
