"""BƯỚC 5B: HÀM TẠO TIỀN XỬ LÝ CHƯA FIT, DÙNG CHUNG CHO CÁC THÀNH VIÊN.

Không chạy fit lúc import, không dùng validation/test học trung bình hoặc danh mục.
Gắn tiền xử lý và estimator trong một Pipeline để sklearn fit lại trong từng fold.
"""
import json
from pathlib import Path
import numpy as np
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def make_preprocessor(feature_group='F1',family='linear',schema=None):
    """Trả ColumnTransformer MỚI, chưa fit.

    family='linear': Linear/Ridge, scale biến số; family='tree': Tree/Forest/
    XGBoost, giữ thang đo biến số. Cả hai đều one-hot vùng và biến lịch danh mục.
    """
    if schema is None:
        schema=json.loads((Path(__file__).resolve().parent/'Ket_qua/feature_schema.json').read_text(encoding='utf-8'))
    if schema.get('status')!='completed' or schema.get('target')!='pickup_count':
        raise ValueError('Incomplete feature schema')
    # Khớp đúng hợp đồng bước 4–5; không chấp nhận schema khác tên biến dù có
    # cùng số lượng cột. Kiểm thử đối chiếu cùng các ca với split_data.validate_schema.
    expected_cat=['zone_id','hour','day_of_week','is_weekend']
    expected_num=['lag_1','lag_2','lag_24','lag_168','rolling_mean_24']
    expected_keys=['service_type','zone_id','target_hour']
    expected_output=expected_keys+['pickup_count','quality_flag']+expected_cat[1:]+expected_num+['history_ready','sample_usable']
    groups=schema.get('feature_groups',{})
    if (schema.get('timezone')!='America/New_York' or schema.get('categorical_features')!=expected_cat or
        schema.get('numeric_features')!=expected_num or schema.get('keys')!=expected_keys or
        schema.get('output_columns')!=expected_output or groups.get('F0')!=expected_cat or
        groups.get('F_lag')!=expected_cat+expected_num[:-1] or groups.get('F1')!=expected_cat+expected_num):
        raise ValueError('Feature contract differs from step 4/split_data')
    if feature_group not in schema.get('feature_groups',{}) or family not in ['linear','tree']:
        raise ValueError('Unknown feature group or model family')
    wanted=schema['feature_groups'][feature_group]
    cat=[c for c in schema['categorical_features'] if c in wanted]
    num=[c for c in schema['numeric_features'] if c in wanted]
    forbidden=set(schema.get('forbidden_features',[]))|{'pickup_count','quality_flag','history_ready','sample_usable','target_hour','service_type'}
    if len(wanted)!=len(set(wanted)) or set(wanted)!=set(cat+num) or set(wanted)&forbidden:
        raise ValueError('Unsafe/inconsistent input feature list')
    # Không gán khoảng cách số học cho zone_id. Danh mục chỉ được học khi fit train.
    # handle_unknown=ignore giữ kích thước cột khi transform danh mục chưa gặp;
    # ứng dụng vẫn phải kiểm tra vùng có thuộc danh sách đã huấn luyện hay không.
    encoder=OneHotEncoder(handle_unknown='ignore',sparse_output=False,dtype=np.float64)
    transforms=[('categorical',encoder,cat)]
    if num:
        transforms.append(('numeric',StandardScaler() if family=='linear' else 'passthrough',num))
    # remainder=drop: nhãn và cờ quản lý không thể lọt vào X dù truyền nhầm cả bảng.
    # Xuất dense vì số mẫu/cột nhỏ sau gom giờ; không cần cơ chế ma trận thưa phức tạp.
    return ColumnTransformer(transforms,remainder='drop',verbose_feature_names_out=True)


def make_model_pipeline(estimator,feature_group='F1',family='linear',schema=None):
    """Tạo pipeline chưa fit; clone bỏ trạng thái đã học của estimator nếu có."""
    return Pipeline([('preprocess',make_preprocessor(feature_group,family,schema)),
                     ('model',clone(estimator))])

# ĐẦU VÀO: schema bước 4 (bản copy trong Ket_qua), nhóm F0/F_lag/F1 và family.
# make_model_pipeline nhận thêm estimator do từng thành viên tự chọn/cấu hình.
# ĐẦU RA: ColumnTransformer/Pipeline chưa fit, không có file dữ liệu scale sẵn.
# DÙNG TIẾP: mỗi người gọi pipeline.fit(X_train,y_train) hoặc GridSearchCV với
# cv=get_cv_indices(train_frame). CV clone pipeline và chỉ fit tiền xử lý trong
# train của fold; sau đó transform validation, không fit lại trên validation.
# Dự đoán dùng pipeline.predict(X_validation/test), không tự fit_transform test.
# Khi lưu mô hình phải lưu cả Pipeline, không chỉ estimator cuối.
