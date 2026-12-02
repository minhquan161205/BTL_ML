"""Kiểm thử baseline, MAE/RMSE, khóa dự đoán và không mở test khi phát triển."""
from pathlib import Path
import sys
import tempfile
import json
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor

SHARED=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(SHARED/'06_Baseline_va_danh_gia'))
import evaluation as metrics
import baselines


def keys():
    return pd.DataFrame(dict(service_type='yellow',zone_id=1,
                             target_hour=pd.date_range('2023-05-01',periods=3,freq='h',tz='America/New_York')))


def write_fixture(folder):
    """18 tập giả nhỏ; không đọc bất cứ file test thật của dự án."""
    folder.mkdir()
    schema=json.loads((SHARED/'04_Tao_dac_trung/Ket_qua/feature_schema.json').read_text(encoding='utf-8'))
    records=[]
    tools=baselines.load_split_tools()
    for service in ['yellow','green']:
        definitions=[('main',name,sub,start) for name,sub,start,end in tools.PARTITIONS]
        definitions += [('cv',name+'_'+side,f'04_CV/{name}',
                         '2023-01-08' if side=='train' else cutoff)
                        for name,cutoff,end in tools.FOLDS for side in ['train','validation']]
        for kind,split,sub,start in definitions:
            # Hai vùng × ba giờ, mỗi tập có cùng trường dữ liệu nhưng không trộn thời gian.
            times=pd.date_range(start,periods=3,freq='h',tz='America/New_York')
            if split=='train': times=pd.date_range('2023-01-08',periods=3,freq='h',tz='America/New_York')
            frames=[]
            for zone in [1,2]:
                df=pd.DataFrame(dict(service_type=service,zone_id=zone,target_hour=times,pickup_count=10,
                                     quality_flag='observed_pickups',hour=times.hour,day_of_week=times.dayofweek,
                                     is_weekend=(times.dayofweek>=5).astype(int),history_ready=True,sample_usable=True))
                for column in schema['numeric_features']: df[column]=9.0
                df['lag_1']=8.0; df['lag_24']=7.0
                frames.append(df[schema['output_columns']])
            frame=pd.concat(frames,ignore_index=True)
            file=Path(service.capitalize())/sub/f'{service}_{split}.parquet'
            target=folder/file; target.parent.mkdir(parents=True,exist_ok=True)
            frame.to_parquet(target,index=False)
            records.append(dict(service=service,kind=kind,split=split,file=file.as_posix(),rows=len(frame)))
    (folder/'feature_schema.json').write_text(json.dumps(schema),encoding='utf-8')
    (folder/'split_manifest.json').write_text(json.dumps(dict(status='completed',datasets=records)),encoding='utf-8')


class BaselineTests(unittest.TestCase):
    def test_nonnumeric_vectors_rejected_and_nullable_numeric_allowed(self):
        for a in [['1','2'],[True,False],np.array(['2023-01-01'],dtype='datetime64[D]')]:
            with self.assertRaises(ValueError): metrics.regression_metrics(a,np.zeros(len(a)))
        self.assertEqual(metrics.regression_metrics(pd.Series([1,2],dtype='Int64'),[1,2])['MAE'],0)

    def test_corrupt_error_run_or_reference_labels_rejected(self):
        table=metrics.make_prediction_table(keys(),[0,2,4],[0,4,1],'a','validation','r1')
        for column in ['error','absolute_error']:
            bad=table.copy(); bad.loc[0,column]=99
            with self.assertRaises(ValueError): metrics.score_prediction_table(bad)
        bad=table.copy(); bad.loc[0,'run_id']='r2'
        with self.assertRaises(ValueError): metrics.score_prediction_table(bad)
        reference=keys(); reference['pickup_count']=[0,2,99]
        with self.assertRaises(ValueError): metrics.score_prediction_table(table,reference)
        bad=table.drop(columns='y_pred_raw').copy(); bad.loc[0,'y_pred']=-1
        with self.assertRaises(ValueError): metrics.score_prediction_table(bad)

    def test_duplicate_or_mislabelled_catalog_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'inputs'; write_fixture(source)
            manifest=json.loads((source/'split_manifest.json').read_text())
            tools=baselines.load_split_tools()
            bad=json.loads(json.dumps(manifest)); bad['datasets'][0]=bad['datasets'][1].copy()
            with self.assertRaises(ValueError): baselines.validate_catalog(bad,tools)
            bad=json.loads(json.dumps(manifest)); bad['datasets'][0]['file']='Yellow/03_Test/yellow_test.parquet'
            with self.assertRaises(ValueError): baselines.validate_catalog(bad,tools)

    def test_changed_development_or_frozen_choice_blocks_test_before_read(self):
        for change in ['source','choice']:
            with self.subTest(change=change),tempfile.TemporaryDirectory() as tmp:
                base=Path(tmp); source=base/'inputs'; output=base/'output'; write_fixture(source)
                baselines.run_baselines(source,output)
                if change=='source':
                    path=source/'Yellow/02_Validation/yellow_validation.parquet'
                    frame=pd.read_parquet(path); frame['pickup_count']=11
                    frame.to_parquet(path,index=False)
                else:
                    path=output/'selected_baseline.json'; selected=json.loads(path.read_text())
                    selected['services']['yellow']['model_name']='zero'
                    path.write_text(json.dumps(selected),encoding='utf-8')
                original=pd.read_parquet
                def guarded(path,*args,**kwargs):
                    if '03_Test' in Path(path).parts: raise AssertionError('Test opened before frozen validation checks')
                    return original(path,*args,**kwargs)
                with patch.object(baselines.pd,'read_parquet',side_effect=guarded):
                    with self.assertRaises(ValueError): baselines.run_baselines(source,output,include_test=True)

    def test_reversed_catalog_still_processes_development_before_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp); source=base/'inputs'; output=base/'output'; write_fixture(source)
            baselines.run_baselines(source,output)
            path=source/'split_manifest.json'; manifest=json.loads(path.read_text())
            manifest['datasets'].reverse(); path.write_text(json.dumps(manifest),encoding='utf-8')
            original=pd.read_parquet; seen=[]
            def guarded(path,*args,**kwargs):
                p=Path(path)
                if p.is_relative_to(source):
                    if '03_Test' in p.parts:
                        self.assertEqual(sum('03_Test' not in x.parts for x in seen),10)
                    seen.append(p)
                return original(path,*args,**kwargs)
            with patch.object(baselines.pd,'read_parquet',side_effect=guarded):
                result=baselines.run_baselines(source,output,include_test=True)
            self.assertTrue(result['test_evaluated'])

    def test_gridsearch_scorers_use_same_clipping_and_negative_sign(self):
        model=DummyRegressor(strategy='constant',constant=-5).fit([[0],[1],[2]],[0,2,4])
        scorers=metrics.make_scorers()
        self.assertAlmostEqual(scorers['MAE'](model,[[0],[1],[2]],[0,2,4]),-2)
        self.assertAlmostEqual(scorers['RMSE'](model,[[0],[1],[2]],[0,2,4]),-np.sqrt(20/3))
    def test_metrics_manual_and_clipping(self):
        score=metrics.regression_metrics([0,2,4],[-3,4,1])
        self.assertAlmostEqual(score['MAE'],5/3)
        self.assertAlmostEqual(score['RMSE'],np.sqrt(13/3))
        self.assertAlmostEqual(score['mean_error'],-1/3)
        self.assertEqual(score['n_samples'],3)
        self.assertAlmostEqual(score['zero_target_fraction'],1/3)
        self.assertEqual(metrics.regression_metrics([0,0],[0,0])['RMSE'],0)

    def test_metrics_reject_invalid_or_misaligned_vectors(self):
        for a,b in [([],[]),([1],[1,2]),([-1],[2]),([1],[np.nan]),([np.inf],[1]),([[1]],[[1]]),([1],[1+2j])]:
            with self.subTest(a=a,b=b),self.assertRaises(ValueError): metrics.regression_metrics(a,b)
        with self.assertRaises(ValueError):
            metrics.regression_metrics(pd.Series([1,2],index=[0,1]),pd.Series([1,2],index=[1,0]))

    def test_large_finite_errors_do_not_overflow_metrics(self):
        score=metrics.regression_metrics([1e308],[0])
        self.assertTrue(np.isfinite(score['RMSE']))
        self.assertEqual(score['MAE'],1e308)

    def test_prediction_keys_raw_values_and_reference(self):
        table=metrics.make_prediction_table(keys(),[0,2,4],[-3,4,1],'example','validation','run1')
        self.assertEqual(table.y_pred_raw.iloc[0],-3)
        self.assertEqual(table.y_pred.iloc[0],0)
        self.assertAlmostEqual(metrics.score_prediction_table(table,keys())['MAE'],5/3)
        bad=table.copy(); bad.loc[0,'y_pred']=1
        with self.assertRaises(ValueError): metrics.score_prediction_table(bad)
        with self.assertRaises(AssertionError): metrics.score_prediction_table(table,keys().iloc[::-1])
        with self.assertRaises(ValueError):
            metrics.make_prediction_table(pd.concat([keys(),keys().iloc[[0]]]),[0,2,4,0],[1,1,1,1],'a','validation')

    def test_baselines_do_not_read_target(self):
        frame=pd.DataFrame(dict(pickup_count=[100,200],lag_1=[1,2],lag_24=[3,4],lag_168=[5,6]))
        before={n:baselines.predict_baseline(frame,n) for n in baselines.BASELINES}
        frame.pickup_count=[999999,999999]
        for n in baselines.BASELINES: np.testing.assert_array_equal(before[n],baselines.predict_baseline(frame,n))
        np.testing.assert_array_equal(before['zero'],[0,0])
        frame.loc[0,'lag_1']=np.nan
        with self.assertRaises(ValueError): baselines.predict_baseline(frame,'lag_1')

    def test_selection_refuses_test_scores(self):
        data=pd.DataFrame([dict(service_type='yellow',split='validation',model_name=n,MAE=1 if n=='lag_168' else 2,RMSE=3) for n in baselines.BASELINES])
        self.assertEqual(baselines.choose_baseline(data)['yellow']['model_name'],'lag_168')
        data['split']='test'
        with self.assertRaises(ValueError): baselines.choose_baseline(data)

    def test_runner_protects_test_and_freezes_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp); inputs=folder/'inputs'; output=folder/'output'
            write_fixture(inputs)
            original=pd.read_parquet
            def guarded(path,*args,**kwargs):
                if '03_Test' in Path(path).parts: raise AssertionError('Development opened test')
                return original(path,*args,**kwargs)
            with patch.object(baselines.pd,'read_parquet',side_effect=guarded):
                report=baselines.run_baselines(inputs,output)
            self.assertFalse(report['test_evaluated']); self.assertEqual(report['prediction_files'],40)
            selected=json.loads((output/'selected_baseline.json').read_text(encoding='utf-8'))
            self.assertFalse(any('03_Test' in name for name in report['source_split_hashes']))
            # Chỉ test GIẢ được mở sau khi yêu cầu rõ ràng; không chọn lại theo test.
            final=baselines.run_baselines(inputs,output,include_test=True)
            self.assertTrue(final['test_evaluated']); self.assertEqual(final['prediction_files'],48)
            self.assertEqual(selected['services'],json.loads((output/'selected_baseline.json').read_text())['services'])
            with self.assertRaises(ValueError): baselines.run_baselines(inputs,output)


if __name__=='__main__':
    unittest.main(verbosity=2)

# ĐẦU VÀO: số liệu tính tay và 18 tập giả trong thư mục tạm.
# ĐẦU RA: kết quả unittest; không đọc test thật hoặc sửa dữ liệu dự án.
# DÙNG TIẾP: kiểm tra các hàm đánh giá dùng chung trước khi thành viên train mô hình.
