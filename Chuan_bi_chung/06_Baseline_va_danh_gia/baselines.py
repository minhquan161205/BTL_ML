"""BƯỚC 6B: DỰ BÁO ĐỐI CHỨNG, CHẤM THEO TẬP ĐÃ CHỐT Ở BƯỚC 5.

Mặc định chỉ đọc train, validation tháng 5 và validation của các fold CV.
Không mở Parquet test tháng 6. Chọn baseline đối chiếu bằng MAE tháng 5.
Chạy: python Chuan_bi_chung/06_Baseline_va_danh_gia/baselines.py
Chỉ khi đã chốt phương án cuối: thêm --include-test để chấm test, giữ nguyên
baseline đã chọn từ lần chạy trước; không lựa chọn bằng kết quả test.
"""
from pathlib import Path
import argparse
import json
import hashlib
import importlib.util
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from evaluation import make_prediction_table, score_prediction_table, KEYS

BASELINES={'zero':None,'lag_1':'lag_1','lag_24':'lag_24','lag_168':'lag_168'}


def predict_baseline(frame,name):
    """Không fit: lấy lịch sử đã có trước giờ mục tiêu, không đọc pickup_count."""
    if name not in BASELINES: raise ValueError('Unknown baseline')
    if frame.empty: raise ValueError('Empty baseline input')
    col=BASELINES[name]
    if col is None: return np.zeros(len(frame),dtype=float)
    if col not in frame: raise ValueError(f'Missing {col}')
    result=frame[col].to_numpy(dtype=float)
    if not np.isfinite(result).all() or (result<0).any():
        raise ValueError('Baseline history missing/nonfinite/negative')
    return result


def choose_baseline(validation_metrics):
    """Chỉ chọn bằng validation chính; MAE rồi RMSE, đồng hạng theo tên."""
    needed={'service_type','split','model_name','MAE','RMSE'}
    if not validation_metrics.columns.is_unique or not needed.issubset(validation_metrics.columns) or validation_metrics.empty:
        raise ValueError('Missing validation metrics')
    if not validation_metrics.split.eq('validation').all():
        raise ValueError('Reference baseline must be selected only on main validation')
    if not validation_metrics.service_type.isin(['yellow','green']).all() or not np.isfinite(validation_metrics[['MAE','RMSE']].to_numpy(dtype=float)).all() or validation_metrics[['MAE','RMSE']].lt(0).any().any():
        raise ValueError('Invalid service or validation scores')
    result={}
    for service, group in validation_metrics.groupby('service_type'):
        if len(group)!=4 or set(group.model_name)!=set(BASELINES):
            raise ValueError('Need all four baselines once per service')
        ordered=group.sort_values(['MAE','RMSE','model_name'])
        best=ordered.iloc[0]
        result[service]=dict(model_name=best.model_name,validation_MAE=float(best.MAE),validation_RMSE=float(best.RMSE))
    return result


def load_split_tools():
    """Nạp bộ kiểm tra bước 5 để không phát sinh cách hiểu tập dữ liệu khác."""
    path=Path(__file__).resolve().parents[1]/'05_Chia_tap_va_tien_xu_ly/split_data.py'
    spec=importlib.util.spec_from_file_location('step5_for_baselines',path)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def validate_catalog(manifest,tools):
    """Phải đủ đúng 18 định danh tập, không dùng số lượng đơn thuần che bản ghi lặp."""
    records=manifest.get('datasets',[])
    expected={(s,'main',name) for s in ['yellow','green'] for name,folder,start,end in tools.PARTITIONS}
    expected|={(s,'cv',name+'_'+side) for s in ['yellow','green'] for name,cutoff,end in tools.FOLDS for side in ['train','validation']}
    actual=[(r.get('service'),r.get('kind'),r.get('split')) for r in records]
    if len(actual)!=18 or len(set(actual))!=18 or set(actual)!=expected:
        raise ValueError('Split catalog has missing/duplicate/unexpected identities')
    if len({r.get('file') for r in records})!=18:
        raise ValueError('Split catalog has duplicate file paths')
    for record in records:
        if not isinstance(record.get('file'),str) or not record['file'] or type(record.get('rows')) is not int or record['rows']<=0:
            raise ValueError('Invalid file path/row count in split catalog')
        relative=Path(record['file'])
        if record['kind']=='main':
            folder=next(p[1] for p in tools.PARTITIONS if p[0]==record['split'])
        else:
            fold=record['split'].removesuffix('_validation').removesuffix('_train')
            folder=f'04_CV/{fold}'
        if relative.is_absolute() or relative.parent!=Path(record['service'].capitalize())/folder or relative.suffix!='.parquet':
            raise ValueError('Split path inconsistent with its declared service/partition')


def run_baselines(input_directory,output_directory,include_test=False):
    source,output=Path(input_directory).resolve(),Path(output_directory).resolve()
    if source==output or source.is_relative_to(output) or output.is_relative_to(source):
        raise ValueError('Input/output directories must be separate')
    project=Path(__file__).resolve().parents[2]
    for folder in ['data_yellow','data_green']:
        raw=(project/folder).resolve()
        if output==raw or output.is_relative_to(raw) or raw.is_relative_to(output):
            raise ValueError('Output overlaps raw source')
    manifest=json.loads((source/'split_manifest.json').read_text(encoding='utf-8'))
    schema=json.loads((source/'feature_schema.json').read_text(encoding='utf-8'))
    if manifest.get('status')!='completed': raise ValueError('Step 5 incomplete')
    split_tools=load_split_tools(); split_tools.validate_schema(schema)
    validate_catalog(manifest,split_tools)
    run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    # Chế độ test cần một lựa chọn validation đã lưu sẵn; không tự tạo lựa chọn mới.
    selection_file=output/'selected_baseline.json'
    previous_manifest=output/'baseline_manifest.json'
    if not include_test and previous_manifest.exists() and json.loads(previous_manifest.read_text(encoding='utf-8')).get('test_evaluated'):
        raise ValueError('This output already contains test scores; use a different development output directory')
    frozen=json.loads(selection_file.read_text(encoding='utf-8')) if include_test else None
    if frozen is not None and (frozen.get('status')!='completed' or frozen.get('selection_split')!='validation'):
        raise ValueError('Missing valid frozen reference baseline')
    development_records=[r for r in manifest['datasets'] if
                      (r['kind']=='main' and r['split'] in ['train','validation']) or
                      (r['kind']=='cv' and r['split'].endswith('_validation'))]
    test_records=[r for r in manifest['datasets'] if r['kind']=='main' and r['split']=='test'] if include_test else []
    # Luôn xử lý đủ phát triển trước; thứ tự trong manifest không thể đẩy test lên trước.
    selected_records=development_records+test_records
    if len(selected_records)!=(12 if include_test else 10):
        raise ValueError('Unexpected development/test split catalog')
    tables=[]; metrics=[]; grouped=[]; hashes={}
    test_guard_passed=False
    for record in selected_records:
        if record['kind']=='main' and record['split']=='test' and not test_guard_passed:
            development=pd.DataFrame(metrics)
            chosen=choose_baseline(development.loc[development.split.eq('validation')])
            if frozen.get('services')!=chosen or frozen.get('development_source_hashes')!=hashes:
                raise ValueError('Frozen baseline/development sources changed; test was not opened')
            test_guard_passed=True
        relative=Path(record['file'])
        # Đường dẫn manifest phải nằm bên trong thư mục tập, không chấp nhận ../.
        path=(source/relative).resolve()
        if not path.is_relative_to(source): raise ValueError('Split path escapes input directory')
        if not include_test and ('03_Test' in relative.parts or '03_Test' in path.relative_to(source).parts):
            raise ValueError('Development run cannot open a test path')
        frame=pd.read_parquet(path)
        split_tools.validate_frame(frame,schema,service=record['service'])
        if len(frame)!=record['rows']: raise ValueError('Split row count differs from manifest')
        with path.open('rb') as stream:
            hashes[relative.as_posix()]=hashlib.file_digest(stream,'sha256').hexdigest()
        split_name=record['split']
        if record['kind']=='main':
            part=next(p for p in split_tools.PARTITIONS if p[0]==split_name)
            folder=part[1]; start,end=part[2:]
        else:
            fold_name=split_name.removesuffix('_validation')
            part=next(p for p in split_tools.FOLDS if p[0]==fold_name)
            folder=f'04_CV/{fold_name}'; start,end=part[1:]
        if not frame.target_hour.ge(split_tools.stamp(start)).all() or not frame.target_hour.lt(split_tools.stamp(end)).all():
            raise ValueError('Split timestamp outside declared period')
        for name in BASELINES:
            predicted=predict_baseline(frame,name)
            prediction_table=make_prediction_table(frame[KEYS],frame.pickup_count,predicted,name,split_name,run_id)
            score=score_prediction_table(prediction_table,frame)
            metrics.append(dict(service_type=record['service'],split=split_name,model_name=name,**score))
            # Dự đoán của từng baseline được lưu riêng để không lẫn thuật toán/tập.
            target=Path(record['service'].capitalize())/folder/f'{record["service"]}_{split_name}_{name}_predictions.parquet'
            tables.append((target,prediction_table))
            for dimension in ['zone_id','hour']:
                errors=prediction_table.copy()
                if dimension=='hour': errors['hour']=errors.target_hour.dt.tz_convert('America/New_York').dt.hour
                for value, group in errors.groupby(dimension,observed=True):
                    grouped.append(dict(service_type=record['service'],split=split_name,model_name=name,
                                        dimension=dimension,value=int(value),**score_prediction_table(group)))
    all_metrics=pd.DataFrame(metrics)
    selected=choose_baseline(all_metrics.loc[all_metrics.split.eq('validation')])
    if frozen is not None and frozen['services']!=selected:
        raise ValueError('Frozen validation baseline no longer matches development results')
    cv=all_metrics.loc[all_metrics.split.str.startswith('Fold_')]
    cv_summary=cv.groupby(['service_type','model_name'],as_index=False).agg(
        MAE_cv_mean=('MAE','mean'),MAE_cv_std=('MAE',lambda x:float(x.std(ddof=0))),
        RMSE_cv_mean=('RMSE','mean'),folds=('split','nunique'))
    if not cv_summary.folds.eq(3).all(): raise ValueError('Need three CV validations')
    # Lưu mean từng fold với trọng số bằng nhau; không trộn với điểm gộp tất cả giờ.
    selection=dict(status='completed',selection_split='validation',criterion='MAE, then RMSE, then name',
                   services=selected,development_source_hashes={k:v for k,v in hashes.items() if '/03_Test/' not in k})
    if frozen is not None and frozen.get('development_source_hashes')!=selection['development_source_hashes']:
        raise ValueError('Development splits changed after baseline reference was frozen')
    output.mkdir(parents=True,exist_ok=True)
    # Nếu ghi bị gián đoạn, trạng thái không còn là completed của lần cũ.
    (output/'baseline_manifest.json').write_text(json.dumps(dict(status='writing',run_id=run_id,
        test_evaluated=include_test),indent=2),encoding='utf-8')
    for relative,table in tables:
        target=output/relative; target.parent.mkdir(parents=True,exist_ok=True)
        table.to_parquet(target,index=False,compression='zstd')
        pd.testing.assert_frame_equal(pd.read_parquet(target),table)
    # Sinh hướng dẫn cùng lần chạy để tên file/số mẫu không bị lệch tài liệu.
    for folder in sorted({relative.parent for relative,table in tables}):
        notes=['# Dự đoán baseline — '+folder.as_posix(),'']
        for relative,table in tables:
            if relative.parent==folder:
                notes.append(f'- {relative.name}: {len(table):,} mẫu; baseline {table.model_name.iloc[0]}.')
        notes+=['','y_true là đáp án; y_pred_raw là dự đoán gốc; y_pred đã chặn âm về 0.',
                'error = y_pred - y_true; absolute_error = |error|. Không làm tròn khi chấm.',
                'Điểm tổng hợp tại baseline_metrics.csv ở Ket_qua; run_id đối chiếu baseline_manifest.json.']
        (output/folder/'README.md').write_text('\n'.join(notes)+'\n',encoding='utf-8')
    if not include_test:
        for service in ['Yellow','Green']:
            held=output/service/'03_Test'; held.mkdir(exist_ok=True)
            (held/'README.md').write_text('Chưa chấm test thật tháng 6. Chỉ tạo dự đoán sau khi nhóm chốt phương án và chạy --include-test.\n',encoding='utf-8')
    all_metrics.to_csv(output/'baseline_metrics.csv',index=False,encoding='utf-8-sig')
    cv_summary.to_csv(output/'baseline_cv_summary.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(grouped).to_csv(output/'baseline_errors_by_zone_hour.csv',index=False,encoding='utf-8-sig')
    (output/'selected_baseline.json').write_text(json.dumps(selection,ensure_ascii=False,indent=2),encoding='utf-8')
    receipt=dict(status='completed',created_utc=datetime.now(timezone.utc).isoformat(),run_id=run_id,test_evaluated=include_test,
                 source_split_hashes=hashes,metrics_rows=len(metrics),prediction_files=len(tables),
                 prediction_rule='zero / lag_1 / lag_24 / lag_168; lags are elapsed hours',
                 clipping='max(0,y_pred_raw); no rounding',cv_std_ddof=0,
                 refit='No learned parameters; baselines use previous completed observed hours only',
                 reference_selection='May validation only; test excluded from selection')
    (output/'baseline_manifest.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    print(all_metrics.loc[all_metrics.split.eq('validation'),['service_type','model_name','MAE','RMSE']].to_string(index=False))
    print('Test evaluated:',include_test,'; prediction files:',len(tables))
    return receipt


if __name__=='__main__':
    shared=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',type=Path,default=shared/'05_Chia_tap_va_tien_xu_ly/Ket_qua')
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'Ket_qua')
    parser.add_argument('--include-test',action='store_true',help='Final evaluation only; requires an existing frozen validation baseline')
    args=parser.parse_args(); run_baselines(args.input,args.output,args.include_test)

# ĐẦU VÀO: file train/validation/CV và schema/manifest bước 5. Không mở test mặc định.
# ĐẦU RA: từng Parquet dự đoán riêng; bảng MAE/RMSE, CV mean/std và lỗi theo vùng/giờ;
# selected_baseline.json chọn bằng tháng 5; baseline_manifest.json ghi nguồn và chế độ.
# DÙNG TIẾP: mỗi thành viên dùng evaluation.py chấm mô hình trên đúng khóa mẫu,
# đối chiếu với baseline cố định riêng cho Yellow/Green. Khi chốt cả nhóm mới chấm test.
# lag_24/168 là giờ thực, không tự gọi là cùng giờ đồng hồ hôm trước/tuần trước qua DST.
