"""BƯỚC 5A (PHIÊN BẢN V2): CHIA TẬP TRAIN / VALIDATION / TEST VÀ 3 FOLD CV CHO BỘ ĐẶC TRƯNG MỞ RỘNG V2.

Không ghi đè lên thư mục Ket_qua/ của V1. Toàn bộ dữ liệu Parquet mới và manifest
được lưu tách biệt tại Ket_qua_v2/ trong Chuan_bi_chung/05_Chia_tap_va_tien_xu_ly/.
Giữ nguyên tuyệt đối các mốc thời gian chia tập, số lượng mẫu (27.110 / 7.440 / 7.200)
và danh sách 10 vùng cố định để đối chiếu công bằng với V1 và các baseline.

Chạy từ thư mục dự án:
    python Chuan_bi_chung/05_Chia_tap_va_tien_xu_ly/split_data_v2.py
"""
from pathlib import Path
import argparse
import hashlib
import json
from datetime import datetime, timezone
from importlib.metadata import version
import numpy as np
import pandas as pd

TZ = 'America/New_York'
KEYS = ['service_type', 'zone_id', 'target_hour']
PARTITIONS = [
    ('train', '01_Train', '2023-01-01', '2023-05-01'),
    ('validation', '02_Validation', '2023-05-01', '2023-06-01'),
    ('test', '03_Test', '2023-06-01', '2023-07-01'),
]
FOLDS = [
    ('Fold_1', '2023-02-01', '2023-03-01'),
    ('Fold_2', '2023-03-01', '2023-04-01'),
    ('Fold_3', '2023-04-01', '2023-05-01'),
]


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stamp(value):
    return pd.Timestamp(value, tz=TZ)


def validate_schema_v2(schema):
    if schema.get('version') != 'v2' or schema.get('status') != 'completed' or schema.get('timezone') != TZ:
        raise ValueError('Incompatible V2 feature schema')
    cat = schema.get('categorical_features', [])
    num = schema.get('numeric_features', [])
    groups = schema.get('feature_groups', {})
    if 'F2' not in groups or set(groups['F2']) != set(cat + num):
        raise ValueError('F2 group must match categorical + numeric V2 features')
    forbidden = set(schema.get('forbidden_features', [])) | {'service_type', 'target_hour', 'pickup_count', 'quality_flag', 'history_ready', 'sample_usable'}
    for gname, cols in groups.items():
        if len(cols) != len(set(cols)) or (set(cols) & forbidden):
            raise ValueError(f'Unsafe columns in group {gname}')


def validate_frame_v2(frame, schema, service=None, ids=None):
    validate_schema_v2(schema)
    if list(frame.columns) != schema['output_columns']:
        raise ValueError('Columns differ from feature_schema_v2')
    if frame.empty or not isinstance(frame['target_hour'].dtype, pd.DatetimeTZDtype):
        raise ValueError('Empty frame or missing timezone')
    if frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
        raise ValueError('Null or duplicate keys')
    if service is not None and set(frame['service_type'].unique()) != {service}:
        raise ValueError('Service mismatch')
    if ids is not None and set(frame['zone_id'].unique()) != set(ids):
        raise ValueError('Frozen zone list mismatch')
    for col in ('history_ready', 'sample_usable'):
        if not pd.api.types.is_bool_dtype(frame[col]) or frame[col].isna().any() or not frame[col].all():
            raise ValueError(f'Invalid readiness flag: {col}')
    if frame['pickup_count'].isna().any() or frame['pickup_count'].lt(0).any():
        raise ValueError('Invalid pickup_count')
    num_cols = schema['numeric_features']
    vals = frame[num_cols].to_numpy(dtype=float)
    if not np.isfinite(vals).all():
        raise ValueError('Non-finite numeric features in V2')


def select_period(frame, start, end):
    return frame.loc[
        frame['target_hour'].ge(stamp(start)) & frame['target_hour'].lt(stamp(end))
    ].sort_values(['target_hour', 'zone_id']).reset_index(drop=True)


def get_cv_indices(train_frame):
    t = train_frame['target_hour']
    if not t.ge(stamp('2023-01-01')).all() or not t.lt(stamp('2023-05-01')).all():
        raise ValueError('CV must only use Jan-Apr training period')
    if not train_frame.groupby('target_hour').size().eq(train_frame['zone_id'].nunique()).all():
        raise ValueError('Incomplete zone grid across timestamps')
    result = []
    for name, cutoff, end in FOLDS:
        a = np.flatnonzero(t.lt(stamp(cutoff)).to_numpy())
        b = np.flatnonzero((t.ge(stamp(cutoff)) & t.lt(stamp(end))).to_numpy())
        if not len(a) or not len(b) or not (t.iloc[a].max() < t.iloc[b].min()):
            raise ValueError(f'Invalid CV fold {name}')
        result.append((a, b))
    return result


def load_split_v2(file_path, feature_group='F2', schema_path=None):
    path = Path(file_path)
    schema_path = Path(schema_path) if schema_path else Path(__file__).resolve().parent / 'Ket_qua_v2/feature_schema_v2.json'
    schema = json.loads(schema_path.read_text(encoding='utf-8'))
    frame = pd.read_parquet(path)
    validate_frame_v2(frame, schema)
    if feature_group not in schema['feature_groups']:
        raise ValueError(f'Unknown V2 feature group: {feature_group}')
    cols = schema['feature_groups'][feature_group]
    return frame[cols].copy(), frame['pickup_count'].copy(), frame[KEYS].copy()


def split_files_v2(input_directory, output_directory, selection_path=None):
    source = Path(input_directory).resolve()
    output = Path(output_directory).resolve()
    if source == output or source.is_relative_to(output) or output.is_relative_to(source):
        raise ValueError('Input and output directories must be separate')

    schema = json.loads((source / 'feature_schema_v2.json').read_text(encoding='utf-8'))
    validate_schema_v2(schema)

    if selection_path is None:
        selection_path = Path(__file__).resolve().parent / 'Ket_qua/selected_zones.json'
    selection = json.loads(Path(selection_path).read_text(encoding='utf-8'))

    pending, summary, sources = [], [], {}
    for service in ('yellow', 'green'):
        path = source / f'{service}_features_ready_v2.parquet'
        frame = pd.read_parquet(path)
        ids = selection['services'][service]['selected_zone_ids']
        validate_frame_v2(frame, schema, service, ids)
        sources[service] = _sha256(path)

        parts = {}
        for split, folder, start, end in PARTITIONS:
            table = select_period(frame, start, end)
            parts[split] = table
            rel = Path(service.capitalize()) / folder / f'{service}_{split}.parquet'
            pending.append((rel, table))
            summary.append({
                'service': service,
                'kind': 'main',
                'split': split,
                'file': rel.as_posix(),
                'rows': len(table),
                'zones': int(table['zone_id'].nunique()),
                'hours': int(table['target_hour'].nunique()),
                'min_hour': str(table['target_hour'].min()),
                'max_hour': str(table['target_hour'].max()),
            })

        train = parts['train']
        for (name, _, _), (a, b) in zip(FOLDS, get_cv_indices(train)):
            for side, idx in [('train', a), ('validation', b)]:
                table = train.iloc[idx].reset_index(drop=True)
                rel = Path(service.capitalize()) / '04_CV' / name / f'{service}_{name.lower()}_{side}.parquet'
                pending.append((rel, table))
                summary.append({
                    'service': service,
                    'kind': 'cv',
                    'split': f'{name}_{side}',
                    'file': rel.as_posix(),
                    'rows': len(table),
                    'zones': int(table['zone_id'].nunique()),
                    'hours': int(table['target_hour'].nunique()),
                    'min_hour': str(table['target_hour'].min()),
                    'max_hour': str(table['target_hour'].max()),
                })

    output.mkdir(parents=True, exist_ok=True)
    for rel, table in pending:
        target = output / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(target, index=False, compression='zstd')

    for folder in sorted({Path(r['file']).parent for r in summary}):
        records = [r for r in summary if Path(r['file']).parent == folder]
        notes = [f'# {folder.as_posix()} (V2 — Đặc trưng mở rộng)', '', 'Các file tại thư mục này:', '']
        for r in records:
            notes.append(f"- {Path(r['file']).name}: {r['rows']:,} mẫu; {r['zones']} vùng; {r['min_hour']} đến {r['max_hour']}.")
        notes += [
            '',
            'Dùng split_data_v2.load_split_v2 để lấy X/y/khóa; không shuffle riêng X hoặc y.',
            'Không fit encoder/scaler trên validation/test.',
        ]
        (output / folder / 'README.md').write_text('\n'.join(notes) + '\n', encoding='utf-8')

    (output / 'feature_schema_v2.json').write_text(json.dumps(schema, ensure_ascii=False, indent=2), encoding='utf-8')
    (output / 'selected_zones.json').write_text(json.dumps(selection, ensure_ascii=False, indent=2), encoding='utf-8')
    preprocessing_config = {
        'version': 'v2',
        'status': 'unfitted_factory_ready',
        'factories': 'preprocessing_v2.py: make_preprocessor_v2 / make_model_pipeline_v2',
        'fit_policy': 'Fit only training data in each CV fold; never fit validation/test.',
        'categorical': 'OneHotEncoder(handle_unknown=ignore, sparse_output=False)',
        'linear_numeric': 'StandardScaler',
        'tree_numeric': 'passthrough',
        'feature_counts_before_encoding': {k: len(v) for k, v in schema['feature_groups'].items()},
        'environment_verified': {name: version(name) for name in ['pandas', 'numpy', 'pyarrow', 'scikit-learn']},
    }
    (output / 'preprocessing_config_v2.json').write_text(json.dumps(preprocessing_config, ensure_ascii=False, indent=2), encoding='utf-8')
    pd.DataFrame(summary).to_csv(output / 'danh_sach_cac_tap_v2.csv', index=False, encoding='utf-8-sig')
    manifest = {
        'version': 'v2',
        'status': 'completed',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'timezone': TZ,
        'source_sha256': sources,
        'main_partitions': PARTITIONS,
        'cv_folds': FOLDS,
        'datasets': summary,
    }
    (output / 'split_manifest_v2.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(pd.DataFrame(summary)[['service', 'kind', 'split', 'rows', 'file']].to_string(index=False), flush=True)
    return manifest


if __name__ == '__main__':
    shared = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, default=shared / '04_Tao_dac_trung/Ket_qua_v2')
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent / 'Ket_qua_v2')
    parser.add_argument('--selection', type=Path, default=None)
    args = parser.parse_args()
    split_files_v2(args.input, args.output, args.selection)
