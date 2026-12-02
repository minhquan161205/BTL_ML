"""Kiểm tra 18 file tập dữ liệu và tiền xử lý thực tế; không train mô hình dự án."""
from pathlib import Path
import importlib.util
import json
import hashlib
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted
import sklearn

SHARED=Path(__file__).resolve().parents[1]


def load(name,file):
    spec=importlib.util.spec_from_file_location(name,SHARED/'05_Chia_tap_va_tien_xu_ly'/file)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def main():
    split=load('split_verify','split_data.py'); prep=load('prep_verify','preprocessing.py')
    out=SHARED/'05_Chia_tap_va_tien_xu_ly/Ket_qua'
    manifest=json.loads((out/'split_manifest.json').read_text(encoding='utf-8'))
    schema=json.loads((out/'feature_schema.json').read_text(encoding='utf-8'))
    step4_schema=json.loads((SHARED/'04_Tao_dac_trung/Ket_qua/feature_schema.json').read_text(encoding='utf-8'))
    assert schema==step4_schema
    assert manifest['status']=='completed' and len(manifest['datasets'])==18
    files=pd.read_csv(out/'danh_sach_cac_tap.csv')
    assert len(files)==18 and files.file.nunique()==18
    checks={}
    for service in ['yellow','green']:
        parent=out/service.capitalize()
        source=SHARED/f'04_Tao_dac_trung/Ket_qua/{service}_features_ready.parquet'
        with source.open('rb') as stream:
            assert hashlib.file_digest(stream,'sha256').hexdigest()==manifest['source_sha256'][service]
        parts={}
        for name,folder,start,end in split.PARTITIONS:
            path=parent/folder/f'{service}_{name}.parquet'
            table=pd.read_parquet(path)
            X,y,keys=split.load_split(path)
            assert len(X)==len(y)==len(keys)==len(table)
            assert X.columns.tolist()==schema['feature_groups']['F1']
            assert table.target_hour.ge(split.stamp(start)).all() and table.target_hour.lt(split.stamp(end)).all()
            assert table.groupby('target_hour').size().eq(10).all()
            assert not table.duplicated(split.KEYS).any()
            parts[name]=table
        assert [len(parts[k]) for k in ['train','validation','test']]==[27110,7440,7200]
        union=pd.concat(parts.values(),ignore_index=True).sort_values(split.KEYS).reset_index(drop=True)
        original=pd.read_parquet(source).sort_values(split.KEYS).reset_index(drop=True)
        pd.testing.assert_frame_equal(union,original)
        assert not union.duplicated(split.KEYS).any()
        cv_checks=[]
        for (name,cutoff,end),(a,b) in zip(split.FOLDS,split.get_cv_indices(parts['train'])):
            folder=parent/'04_CV'/name
            train=pd.read_parquet(folder/f'{service}_{name.lower()}_train.parquet')
            val=pd.read_parquet(folder/f'{service}_{name.lower()}_validation.parquet')
            pd.testing.assert_frame_equal(train,parts['train'].iloc[a].reset_index(drop=True))
            pd.testing.assert_frame_equal(val,parts['train'].iloc[b].reset_index(drop=True))
            assert train.target_hour.max()<val.target_hour.min()
            assert train.target_hour.lt(split.stamp('2023-05-01')).all()
            assert val.target_hour.lt(split.stamp('2023-05-01')).all()
            X=train[schema['feature_groups']['F1']]; V=val[schema['feature_groups']['F1']]
            linear=prep.make_preprocessor(schema=schema)
            try: check_is_fitted(linear)
            except NotFittedError: pass
            else: raise AssertionError('Factory unexpectedly returned fitted transformer')
            linear.fit(X)
            scaler=linear.named_transformers_['numeric']
            np.testing.assert_allclose(scaler.mean_,X[schema['numeric_features']].mean().to_numpy(),rtol=1e-12)
            means=scaler.mean_.copy()
            transformed=linear.transform(V)
            np.testing.assert_array_equal(scaler.mean_,means)
            assert transformed.shape==(len(V),48) and np.isfinite(transformed).all()
            encoder=linear.named_transformers_['categorical']
            for col,categories in zip(schema['categorical_features'],encoder.categories_):
                assert set(categories)==set(X[col].unique())
            tree=prep.make_preprocessor(family='tree',schema=schema).fit(X)
            np.testing.assert_array_equal(tree.transform(V)[:,-5:],V[schema['numeric_features']].to_numpy())
            # F0 dùng cùng dòng nhưng chỉ lấy vùng/lịch, không fit numeric scaler.
            f0=prep.make_preprocessor('F0',schema=schema).fit(X)
            assert f0.transform(V).shape==(len(V),43)
            cv_checks.append(dict(fold=name,train_rows=len(train),validation_rows=len(val),
                                  encoded_F1_columns=48,encoded_F0_columns=43,
                                  scaler_fit_on_fold_train_only=True))
        checks[service]=dict(train_rows=len(parts['train']),validation_rows=len(parts['validation']),
                             test_rows=len(parts['test']),main_partitions_exact_step4=True,
                             input_hash_unchanged=True,cv=cv_checks)
    result=dict(status='passed',created_utc=datetime.now(timezone.utc).isoformat(),
                sklearn_version=sklearn.__version__,separate_dataset_files=18,services=checks,
                project_models_trained=False,preprocessors_saved_fitted=False)
    target=Path(__file__).resolve().parent/'Ket_qua/kiem_chung_buoc_5.json'
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print('PASSED: 18 separate split files; exact step-4 union; chronological CV; real preprocessors fit only fold-train; no project model trained.')


if __name__=='__main__':
    main()

# ĐẦU VÀO: dữ liệu/schema bước 4, manifest và 18 Parquet bước 5, code tiền xử lý.
# ĐẦU RA: Ket_qua/kiem_chung_buoc_5.json. Các scaler được fit chỉ để kiểm chứng,
# không lưu vào gói bàn giao và không tái sử dụng khi nhóm huấn luyện/CV.
# DÙNG TIẾP: xác nhận các file riêng và pipeline trước khi chạy baseline bước 6.
