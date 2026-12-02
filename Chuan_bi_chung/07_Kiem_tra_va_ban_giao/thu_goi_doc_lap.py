"""Thử dùng phần bàn giao trong thư mục tạm, không dựa vào đường dẫn máy gốc.

Chỉ dùng DummyRegressor để thử fit/predict/lưu/nạp Pipeline; không đánh giá
các thuật toán dự án và không mở test tháng 6.
"""
from pathlib import Path
import shutil
import tempfile
import subprocess
import sys
import json
from datetime import datetime, timezone


def main():
    shared=Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix='taxi-foundation-') as tmp:
        sandbox=Path(tmp); copy=sandbox/'Chuan_bi_chung'
        # Chỉ cần bước 5 + module đánh giá để bắt đầu train; không copy nguồn thô.
        shutil.copytree(shared/'05_Chia_tap_va_tien_xu_ly',copy/'05_Chia_tap_va_tien_xu_ly',
                        ignore=shutil.ignore_patterns('__pycache__'))
        (copy/'06_Baseline_va_danh_gia').mkdir()
        shutil.copy2(shared/'06_Baseline_va_danh_gia/evaluation.py',copy/'06_Baseline_va_danh_gia/evaluation.py')
        code=r'''
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import joblib
from sklearn.dummy import DummyRegressor
root=Path.cwd()/'Chuan_bi_chung'
sys.path.insert(0,str(root/'05_Chia_tap_va_tien_xu_ly'))
sys.path.insert(0,str(root/'06_Baseline_va_danh_gia'))
import split_data,preprocessing,evaluation
for module in [split_data,preprocessing,evaluation]:
    assert Path(module.__file__).resolve().is_relative_to(root)
original=pd.read_parquet
def guarded(path,*args,**kwargs):
    if '03_Test' in Path(path).parts: raise AssertionError('Smoke test must not open final test')
    return original(path,*args,**kwargs)
pd.read_parquet=guarded
checks={}
for service in ['yellow','green']:
    folder=root/'05_Chia_tap_va_tien_xu_ly/Ket_qua'/service.capitalize()
    train_path=folder/'01_Train'/f'{service}_train.parquet'
    val_path=folder/'02_Validation'/f'{service}_validation.parquet'
    train=pd.read_parquet(train_path)
    X,y,keys=split_data.load_split(train_path)
    V,vy,vkeys=split_data.load_split(val_path)
    assert len(split_data.get_cv_indices(train))==3
    pipe=preprocessing.make_model_pipeline(DummyRegressor(),family='linear')
    pipe.fit(X,y)
    prediction=pipe.predict(V.head(128))
    artifact=Path.cwd()/f'{service}_smoke_only.joblib'
    joblib.dump(pipe,artifact)
    np.testing.assert_array_equal(joblib.load(artifact).predict(V.head(128)),prediction)
    table=evaluation.make_prediction_table(vkeys.head(128),vy.head(128),prediction,'smoke_dummy','validation')
    evaluation.score_prediction_table(table,reference_keys=pd.read_parquet(val_path).head(128))
    assert set(evaluation.make_scorers())=={'MAE','RMSE'}
    checks[service]={'train_rows':len(X),'validation_rows':len(V),'serialized_pipeline_prediction_matches':True}
print(json.dumps({'status':'passed','checks':checks,'test_opened':False,'estimator':'DummyRegressor smoke only'}))
'''
        result=subprocess.run([sys.executable,'-X','utf8','-c',code],cwd=sandbox,
                              capture_output=True,text=True,encoding='utf-8')
        if result.returncode:
            raise RuntimeError(result.stdout+'\n'+result.stderr)
        receipt=json.loads(result.stdout.strip().splitlines()[-1])
        receipt['created_utc']=datetime.now(timezone.utc).isoformat()
        target=Path(__file__).resolve().parent/'Ket_qua/thu_goi_doc_lap.json'
        target.write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    print('PASS: copied package imports, CV, fit/predict and pipeline serialization work in a separate folder; test not opened.')


if __name__=='__main__':
    main()

# ĐẦU VÀO: bước 5 đã tách tập và evaluation.py bước 6; không cần dữ liệu gốc.
# ĐẦU RA: Ket_qua/thu_goi_doc_lap.json; mọi mô hình thử chỉ ở thư mục tạm tự dọn.
# DÙNG TIẾP: kiểm tra tính di chuyển/bàn giao của dữ liệu và các hàm trước phần chính.
