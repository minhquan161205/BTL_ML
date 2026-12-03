"""BƯỚC 5B (PHIÊN BẢN V2): TIỀN XỬ LÝ CHƯA FIT CHO BỘ ĐẶC TRƯNG MỞ RỘNG V2."""
import json
from pathlib import Path
import numpy as np
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def make_preprocessor_v2(feature_group='F2', family='linear', schema=None):
    """Trả về ColumnTransformer chưa fit cho V2 (F0_v2 / F_lag_v2 / F_ts_v2 / F2)."""
    if schema is None:
        schema_path = Path(__file__).resolve().parent / 'Ket_qua_v2/feature_schema_v2.json'
        schema = json.loads(schema_path.read_text(encoding='utf-8'))
    if schema.get('version') != 'v2' or schema.get('status') != 'completed':
        raise ValueError('Incomplete V2 feature schema')
    if feature_group not in schema['feature_groups'] or family not in ('linear', 'tree'):
        raise ValueError('Unknown V2 feature group or model family')

    wanted = schema['feature_groups'][feature_group]
    cat = [c for c in schema['categorical_features'] if c in wanted]
    num = [c for c in schema['numeric_features'] if c in wanted]

    encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False, dtype=np.float64)
    transforms = [('categorical', encoder, cat)]
    if num:
        transforms.append(('numeric', StandardScaler() if family == 'linear' else 'passthrough', num))
    return ColumnTransformer(transforms, remainder='drop', verbose_feature_names_out=True)


def make_model_pipeline_v2(estimator, feature_group='F2', family='linear', schema=None):
    return Pipeline([
        ('preprocess', make_preprocessor_v2(feature_group, family, schema)),
        ('model', clone(estimator)),
    ])
