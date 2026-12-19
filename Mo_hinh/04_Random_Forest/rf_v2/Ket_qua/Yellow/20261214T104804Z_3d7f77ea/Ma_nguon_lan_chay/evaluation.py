"""BƯỚC 6A: CHẤM HỒI QUY VÀ LƯU DỰ ĐOÁN THEO QUY TẮC CHUNG.

MAE/RMSE tính theo lượt đón trên một mẫu vùng–giờ, càng nhỏ càng tốt.
Dự báo âm chặn về 0; không làm tròn khi chấm. Giữ giá trị thô để truy vết.
"""
import numpy as np
import pandas as pd

KEYS=['service_type','zone_id','target_hour']


def _vector(values,name):
    """Chỉ nhận vector một chiều, không rỗng, hữu hạn; không tự ghép/mất dòng."""
    raw=np.asarray(values)
    dtype=getattr(values,'dtype',raw.dtype)
    if (raw.ndim!=1 or not len(raw) or not pd.api.types.is_numeric_dtype(dtype) or
        pd.api.types.is_bool_dtype(dtype) or np.iscomplexobj(raw)):
        raise ValueError(f'{name} must be a nonempty real 1-D vector')
    try: result=raw.astype(float)
    except (ValueError,TypeError) as exc: raise ValueError(f'{name} must be numeric') from exc
    if not np.isfinite(result).all(): raise ValueError(f'{name} contains NaN/infinity')
    return result


def _align(y_true,y_pred):
    if isinstance(y_true,pd.Series) and isinstance(y_pred,pd.Series) and not y_true.index.equals(y_pred.index):
        raise ValueError('Series indexes differ; do not compare different sample orders')
    actual=_vector(y_true,'y_true'); raw=_vector(y_pred,'y_pred')
    if actual.shape!=raw.shape or (actual<0).any():
        raise ValueError('Mismatched vector lengths or negative true counts')
    return actual,raw,np.maximum(raw,0)


def regression_metrics(y_true,y_pred):
    """Trả n_samples, MAE, RMSE, mean_error và tỷ lệ nhãn 0, không cần fit.

    mean_error = dự báo - thực tế; dương là dự báo thừa, âm là thiếu.
    Phép chuẩn hóa theo sai số lớn nhất chỉ để tránh tràn số khi cộng/bình phương,
    không phải chuẩn hóa dữ liệu học và không thay định nghĩa MAE/RMSE.
    """
    actual,raw,predicted=_align(y_true,y_pred)
    errors=predicted-actual
    scale=float(np.max(np.abs(errors)))
    normalized=errors/scale if scale else np.zeros_like(errors)
    return dict(n_samples=len(actual),MAE=float(scale*np.mean(np.abs(normalized))),
                RMSE=float(scale*np.sqrt(np.mean(normalized**2))),
                mean_error=float(scale*np.mean(normalized)),
                zero_target_fraction=float(np.mean(actual==0)))


def count_mae(y_true,y_pred):
    """MAE với cùng quy tắc chặn âm, dùng cả trong tìm siêu tham số."""
    return regression_metrics(y_true,y_pred)['MAE']


def count_rmse(y_true,y_pred):
    return regression_metrics(y_true,y_pred)['RMSE']


def make_scorers():
    """Scorer cho GridSearchCV: điểm sklearn là số ÂM vì nó chọn điểm lớn nhất.

    Dùng scoring=make_scorers(), refit='MAE'. Muốn báo MAE/RMSE dương từ
    cv_results_ phải đổi dấu mean_test_MAE/mean_test_RMSE. Không đổi dấu std.
    """
    from sklearn.metrics import make_scorer
    return {'MAE':make_scorer(count_mae,greater_is_better=False),
            'RMSE':make_scorer(count_rmse,greater_is_better=False)}


def validate_keys(keys):
    if not keys.columns.is_unique or not set(KEYS).issubset(keys.columns) or keys.empty:
        raise ValueError('Missing/duplicate key columns or empty key table')
    if keys[KEYS].isna().any().any() or keys.duplicated(KEYS).any():
        raise ValueError('Null/duplicate sample keys')
    if keys.service_type.nunique()!=1 or not keys.service_type.isin(['yellow','green']).all():
        raise ValueError('Evaluate one valid service at a time')
    if not isinstance(keys.target_hour.dtype,pd.DatetimeTZDtype):
        raise ValueError('Prediction keys must have timezone-aware timestamps')
    zones=keys.zone_id
    if not pd.api.types.is_numeric_dtype(zones) or pd.api.types.is_bool_dtype(zones) or pd.api.types.is_complex_dtype(zones) or not (zones.between(1,263)&zones.eq(zones.round())).all():
        raise ValueError('Prediction zones must be integer codes 1..263')
    utc=keys.target_hour.dt.tz_convert('UTC')
    if not utc.eq(utc.dt.floor('h')).all():
        raise ValueError('Prediction timestamps must be aligned to hour starts')


def make_prediction_table(keys,y_true,y_pred,model_name,split,run_id='unspecified'):
    """Ghép đúng thứ tự khóa với đáp án/dự đoán; không merge theo index mơ hồ."""
    validate_keys(keys)
    for values in [y_true,y_pred]:
        if isinstance(values,pd.Series) and not values.index.equals(keys.index):
            raise ValueError('Prediction/label index differs from sample-key order')
    actual,raw,predicted=_align(y_true,y_pred)
    if len(keys)!=len(actual) or not isinstance(model_name,str) or not model_name or not isinstance(split,str) or not split:
        raise ValueError('Invalid length/model name/split')
    table=keys[KEYS].copy().reset_index(drop=True)
    table['model_name']=model_name; table['split']=split
    table['run_id']=str(run_id)
    table['y_true']=actual; table['y_pred_raw']=raw; table['y_pred']=predicted
    table['error']=predicted-actual
    table['absolute_error']=np.abs(table.error)
    return table


def score_prediction_table(table,reference_keys=None):
    """Chấm MỘT mô hình trên MỘT tập; tùy chọn đối chiếu khóa tập chuẩn."""
    validate_keys(table)
    if not {'model_name','split','y_true','y_pred'}.issubset(table.columns):
        raise ValueError('Missing prediction columns')
    if table[['model_name','split']].isna().any().any() or table.model_name.nunique()!=1 or table.split.nunique()!=1:
        raise ValueError('Score one model/split per table')
    if 'run_id' in table and (table.run_id.isna().any() or table.run_id.nunique()!=1):
        raise ValueError('Do not mix predictions from different runs')
    if reference_keys is not None:
        validate_keys(reference_keys)
        pd.testing.assert_frame_equal(table[KEYS].reset_index(drop=True),
                                      reference_keys[KEYS].reset_index(drop=True),check_dtype=False)
        # Có thể truyền cả tập gốc thay vì chỉ khóa để đối chiếu cả đáp án.
        for label in ['pickup_count','y_true']:
            if label in reference_keys:
                if not np.array_equal(_vector(table.y_true,'y_true'),_vector(reference_keys[label],'reference target')):
                    raise ValueError('Prediction table labels differ from reference data')
    if 'y_pred_raw' in table:
        _,_,clipped=_align(table.y_true,table.y_pred_raw)
        if not np.array_equal(clipped,_vector(table.y_pred,'y_pred')):
            raise ValueError('Stored predictions do not match clipping rule')
    actual,raw,predicted=_align(table.y_true,table.y_pred)
    if (raw<0).any():
        raise ValueError('Stored y_pred must be clipped; use y_pred_raw for original values')
    # Không chấm trên bảng có cột sai số cũ/sai, kể cả khi y_pred hiện đã đúng.
    for column,expected in [('error',predicted-actual),('absolute_error',np.abs(predicted-actual))]:
        if column in table and not np.allclose(_vector(table[column],column),expected,rtol=1e-12,atol=1e-12):
            raise ValueError(f'Inconsistent stored {column}')
    return regression_metrics(table.y_true,table.y_pred)

# ĐẦU VÀO: y_true, y_pred cùng thứ tự, hoặc bảng dự đoán có khóa vùng–giờ.
# ĐẦU RA: dict MAE/RMSE và bảng có dự đoán thô, dự đoán chặn âm, sai số có dấu.
# DÙNG TIẾP: baseline và tất cả mô hình gọi cùng các hàm này khi CV/validation/test.
# GridSearchCV dùng make_scorers để chặn dự báo âm nhất quán cả lúc chọn tham số.
# Không lấy Accuracy/F1 cho bài hồi quy; không tự bỏ mẫu NaN hoặc làm tròn để chấm.
