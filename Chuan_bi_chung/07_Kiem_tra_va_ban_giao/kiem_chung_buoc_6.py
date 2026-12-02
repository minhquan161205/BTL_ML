"""Đối chiếu mọi dự đoán baseline và độ đo với split gốc và sklearn.

Chế độ phát triển: không đọc Parquet test thật của dự án.
"""
from pathlib import Path
import json
import hashlib
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


def main():
    shared=Path(__file__).resolve().parents[1]
    inputs=shared/'05_Chia_tap_va_tien_xu_ly/Ket_qua'
    output=shared/'06_Baseline_va_danh_gia/Ket_qua'
    report=json.loads((output/'baseline_manifest.json').read_text(encoding='utf-8'))
    assert report['status']=='completed' and report['test_evaluated'] is False
    assert report['prediction_files']==40 and report['metrics_rows']==40
    assert not any('03_Test' in p for p in report['source_split_hashes'])
    assert not list(output.glob('*/03_Test/*.parquet'))
    manifest=json.loads((inputs/'split_manifest.json').read_text(encoding='utf-8'))
    metrics=pd.read_csv(output/'baseline_metrics.csv')
    cv=pd.read_csv(output/'baseline_cv_summary.csv')
    grouped=pd.read_csv(output/'baseline_errors_by_zone_hour.csv')
    selected=json.loads((output/'selected_baseline.json').read_text(encoding='utf-8'))
    assert selected['selection_split']=='validation'
    independent=[]; independent_groups=[]; predicted_rows=0
    for record in manifest['datasets']:
        if (record['kind']=='main' and record['split'] in ['train','validation']) or (record['kind']=='cv' and record['split'].endswith('_validation')):
            source=inputs/record['file']
            with source.open('rb') as stream:
                assert hashlib.file_digest(stream,'sha256').hexdigest()==report['source_split_hashes'][record['file']]
            frame=pd.read_parquet(source)
            folder=Path(record['file']).parent
            for name in ['zero','lag_1','lag_24','lag_168']:
                path=output/folder/f'{record["service"]}_{record["split"]}_{name}_predictions.parquet'
                table=pd.read_parquet(path)
                pd.testing.assert_frame_equal(table[['service_type','zone_id','target_hour']],frame[['service_type','zone_id','target_hour']])
                np.testing.assert_array_equal(table.y_true.to_numpy(),frame.pickup_count.to_numpy(dtype=float))
                expected=np.zeros(len(frame)) if name=='zero' else frame[name].to_numpy(dtype=float)
                np.testing.assert_array_equal(table.y_pred,expected)
                np.testing.assert_array_equal(table.y_pred_raw,expected)
                np.testing.assert_array_equal(table.error,expected-table.y_true.to_numpy())
                np.testing.assert_array_equal(table.absolute_error,np.abs(expected-table.y_true.to_numpy()))
                assert table.run_id.eq(report['run_id']).all()
                mae=mean_absolute_error(table.y_true,expected)
                rmse=float(np.sqrt(mean_squared_error(table.y_true,expected)))
                score=metrics.loc[metrics.service_type.eq(record['service']) & metrics.split.eq(record['split']) & metrics.model_name.eq(name)]
                assert len(score)==1 and int(score.n_samples.iloc[0])==len(frame)
                np.testing.assert_allclose([score.MAE.iloc[0],score.RMSE.iloc[0]],[mae,rmse],rtol=1e-12)
                independent.append(dict(service_type=record['service'],split=record['split'],model_name=name,MAE=mae,RMSE=rmse))
                # Kiểm tra cả bảng phân tích lỗi, không chỉ điểm tổng thể.
                for dimension in ['zone_id','hour']:
                    group_values=table.zone_id if dimension=='zone_id' else table.target_hour.dt.tz_convert('America/New_York').dt.hour
                    for value, positions in group_values.groupby(group_values).groups.items():
                        subset=table.loc[positions]
                        independent_groups.append(dict(service_type=record['service'],split=record['split'],model_name=name,
                            dimension=dimension,value=int(value),n_samples=len(subset),
                            MAE=mean_absolute_error(subset.y_true,subset.y_pred),
                            RMSE=float(np.sqrt(mean_squared_error(subset.y_true,subset.y_pred))),
                            mean_error=float(np.mean(subset.y_pred-subset.y_true)),
                            zero_target_fraction=float(np.mean(subset.y_true==0))))
                predicted_rows+=len(table)
    independent=pd.DataFrame(independent)
    for (service,name),group in independent.loc[independent.split.str.startswith('Fold_')].groupby(['service_type','model_name']):
        summary=cv.loc[cv.service_type.eq(service)&cv.model_name.eq(name)].iloc[0]
        np.testing.assert_allclose([summary.MAE_cv_mean,summary.MAE_cv_std],
                                  [group.MAE.mean(),np.std(group.MAE,ddof=0)],rtol=1e-12,atol=1e-12)
    for service,group in independent.loc[independent.split.eq('validation')].groupby('service_type'):
        best=group.sort_values(['MAE','RMSE','model_name']).iloc[0]
        assert selected['services'][service]['model_name']==best.model_name
    assert len(metrics)==40 and len(independent)==40
    assert not grouped.split.eq('test').any()
    sort=['service_type','split','model_name','dimension','value']
    pd.testing.assert_frame_equal(grouped.sort_values(sort).reset_index(drop=True),
        pd.DataFrame(independent_groups)[grouped.columns].sort_values(sort).reset_index(drop=True),
        check_dtype=False,rtol=1e-12,atol=1e-12)
    receipt=dict(status='passed',created_utc=datetime.now(timezone.utc).isoformat(),prediction_files=40,
                 prediction_rows=predicted_rows,metrics_match_sklearn=True,
                 cv_mean_std_verified=True,reference_chosen_only_on_validation=True,
                 grouped_error_rows_verified=len(grouped),
                 test_scores_generated=False)
    target=Path(__file__).resolve().parent/'Ket_qua/kiem_chung_buoc_6.json'
    target.write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    print('PASS: 40 prediction files, exact split keys/history, sklearn scores, CV summary and validation-only selection; no test scores.')


if __name__=='__main__':
    main()

# ĐẦU VÀO: 10 tập train/validation/CV bước 5 (không gồm test), kết quả bước 6.
# ĐẦU RA: Ket_qua/kiem_chung_buoc_6.json lưu chứng cứ đối chiếu.
# DÙNG TIẾP: bảo đảm nhóm chấm các mô hình bằng cùng quy tắc với baseline.
