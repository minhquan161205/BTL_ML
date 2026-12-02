"""Kiểm thử chia thời gian, tách X/y và tiền xử lý chỉ học từ train.

Không huấn luyện bốn mô hình dự án; DummyRegressor chỉ kiểm tra cơ chế Pipeline.
"""
from pathlib import Path
import importlib.util
import json
import tempfile
import unittest
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted
from sklearn.model_selection import cross_validate

SHARED=Path(__file__).resolve().parents[1]


def load(name,file):
    spec=importlib.util.spec_from_file_location(name,SHARED/'05_Chia_tap_va_tien_xu_ly'/file)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


split=load('split_step5','split_data.py')
prep=load('prep_step5','preprocessing.py')
SCHEMA=json.loads((SHARED/'04_Tao_dac_trung/Ket_qua/feature_schema.json').read_text(encoding='utf-8'))


def fixture():
    # Hai vùng cùng đầy đủ giờ, bắt đầu sau warmup 168 giờ như dữ liệu thật.
    times=pd.date_range('2023-01-08','2023-07-01',freq='h',inclusive='left',tz=split.TZ)
    parts=[]
    for zone in [1,2]:
        frame=pd.DataFrame(dict(service_type='yellow',zone_id=zone,target_hour=times,pickup_count=10,
                                quality_flag='observed_pickups',hour=times.hour,
                                day_of_week=times.dayofweek,is_weekend=(times.dayofweek>=5).astype(int),
                                history_ready=True,sample_usable=True))
        for col in SCHEMA['numeric_features']: frame[col]=1.0
        parts.append(frame)
    return pd.concat(parts,ignore_index=True)[SCHEMA['output_columns']]


class SplitTests(unittest.TestCase):
    def test_ready_flags_null_or_wrong_type_are_rejected(self):
        for column in ['history_ready','sample_usable']:
            data=fixture()
            data[column]=data[column].astype('boolean')
            data.loc[0,column]=pd.NA
            with self.assertRaises(ValueError): split.validate_frame(data,SCHEMA)
            data=fixture(); data[column]=1
            with self.assertRaises(ValueError): split.validate_frame(data,SCHEMA)

    def test_calendar_quality_target_and_service_are_checked(self):
        for column,value in [('hour',99),('day_of_week',9),('is_weekend',7),
                             ('quality_flag','assumed_zero_source_complete'),
                             ('service_type','unknown'),('zone_id',264)]:
            data=fixture(); data.loc[0,column]=value
            with self.subTest(column=column),self.assertRaises(ValueError):
                split.validate_frame(data,SCHEMA)
        data=fixture(); data['pickup_count']=True
        with self.assertRaises(ValueError): split.validate_frame(data,SCHEMA)

    def test_schema_contract_shared_by_both_modules(self):
        for change in ['timezone','output_columns','numeric_features']:
            bad=json.loads(json.dumps(SCHEMA))
            if change=='timezone': bad[change]='UTC'
            elif change=='output_columns': bad[change][0]='wrong'
            else: bad[change][0]='unapproved_feature'
            with self.assertRaises(ValueError): split.validate_schema(bad)
            with self.assertRaises(ValueError): prep.make_preprocessor(schema=bad)

    def test_cv_rejects_duplicate_or_incomplete_zone_grid(self):
        train=split.select_period(fixture(),'2023-01-01','2023-05-01')
        with self.assertRaises(ValueError): split.get_cv_indices(train[['target_hour']])
        with self.assertRaises(ValueError): split.get_cv_indices(pd.concat([train,train.iloc[[0]]],ignore_index=True))
        with self.assertRaises(ValueError): split.get_cv_indices(train.iloc[1:])

    def test_split_files_is_reproducible_and_updates_readmes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); source=root/'input'; output=root/'output'; source.mkdir()
            base=fixture()
            schema=json.loads(json.dumps(SCHEMA))
            for info in schema['services']:
                info.update(zones=2,usable_rows=len(base),excluded_rows=336,input_rows=len(base)+336)
            (source/'feature_schema.json').write_text(json.dumps(schema),encoding='utf-8')
            selection={'status':'completed','timezone':split.TZ,'services':{
                s:dict(selected_zone_ids=[1,2],selected_count=2,selected_hourly_rows=len(base)+336)
                for s in ['yellow','green']}}
            meta=root/'selected_zones.json'; meta.write_text(json.dumps(selection),encoding='utf-8')
            base.to_parquet(source/'yellow_features_ready.parquet',index=False)
            with self.assertRaises(FileNotFoundError): split.split_files(source,output,meta)
            self.assertFalse(output.exists())
            green=base.copy(); green['service_type']='green'
            green.to_parquet(source/'green_features_ready.parquet',index=False)
            result=split.split_files(source,output,meta)
            self.assertEqual(len(result['datasets']),18)
            self.assertEqual(len(list(output.rglob('*.parquet'))),18)
            readme=output/'Yellow/01_Train/README.md'
            self.assertIn('5,422',readme.read_text(encoding='utf-8'))
            self.assertIn('unfitted_factory_ready',(output/'preprocessing_config.json').read_text(encoding='utf-8'))

    def test_sklearn_cv_really_refits_preprocessing_each_fold(self):
        train=split.select_period(fixture(),'2023-01-01','2023-05-01')
        for c in SCHEMA['numeric_features']: train[c]=np.arange(len(train),dtype=float)
        indices=split.get_cv_indices(train)
        pipeline=prep.make_model_pipeline(DummyRegressor(),schema=SCHEMA)
        X=train[SCHEMA['feature_groups']['F1']]
        result=cross_validate(pipeline,X,train.pickup_count,cv=indices,
                              scoring='neg_mean_absolute_error',return_estimator=True)
        for (a,b),fitted in zip(indices,result['estimator']):
            means=fitted.named_steps['preprocess'].named_transformers_['numeric'].mean_
            np.testing.assert_allclose(means,X.iloc[a][SCHEMA['numeric_features']].mean().to_numpy())
        with self.assertRaises(NotFittedError): check_is_fitted(pipeline.named_steps['preprocess'])

    def test_main_splits_and_cv_boundaries(self):
        frame=fixture()
        parts={name:split.select_period(frame,start,end) for name,folder,start,end in split.PARTITIONS}
        self.assertEqual([len(parts[x]) for x in ['train','validation','test']],[5422,1488,1440])
        self.assertEqual(sum(map(len,parts.values())),len(frame))
        for name,table in parts.items():
            self.assertTrue(table.groupby('target_hour').size().eq(2).all())
        self.assertLess(parts['train'].target_hour.max(),parts['validation'].target_hour.min())
        self.assertLess(parts['validation'].target_hour.max(),parts['test'].target_hour.min())
        indices=split.get_cv_indices(parts['train'])
        self.assertEqual([(len(a),len(b)) for a,b in indices],[(1152,1344),(2496,1486),(3982,1440)])
        for a,b in indices:
            self.assertFalse(set(a)&set(b))
            ta=parts['train'].iloc[a].target_hour; tb=parts['train'].iloc[b].target_hour
            self.assertLess(ta.max(),tb.min())
            self.assertFalse(set(ta)&set(tb))

    def test_cv_refuses_future_and_schema_refuses_target(self):
        with self.assertRaises(ValueError): split.get_cv_indices(fixture())
        bad=json.loads(json.dumps(SCHEMA))
        bad['categorical_features'][0]='pickup_count'
        bad['feature_groups']['F0'][0]='pickup_count'
        bad['feature_groups']['F_lag'][0]='pickup_count'
        bad['feature_groups']['F1'][0]='pickup_count'
        with self.assertRaises(ValueError): split.validate_schema(bad)
        with self.assertRaises(ValueError): prep.make_preprocessor(schema=bad)

    def test_load_split_keeps_labels_out_of_X(self):
        frame=split.select_period(fixture(),'2023-01-01','2023-05-01')
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'yellow_train.parquet'; meta=Path(tmp)/'feature_schema.json'
            frame.to_parquet(path,index=False); meta.write_text(json.dumps(SCHEMA),encoding='utf-8')
            X,y,keys=split.load_split(path,schema_path=meta)
            self.assertEqual(list(X.columns),SCHEMA['feature_groups']['F1'])
            self.assertEqual(len(X),len(y)); self.assertEqual(len(y),len(keys))
            self.assertNotIn('pickup_count',X.columns)
            self.assertTrue(y.eq(10).all())
            self.assertEqual(keys.target_hour.tolist(),frame.target_hour.tolist())

    def test_scaler_learns_train_only_and_tree_keeps_values(self):
        train=fixture().head(2).copy()
        for c in SCHEMA['numeric_features']: train[c]=[0.0,2.0]
        extreme=train.copy()
        for c in SCHEMA['numeric_features']: extreme[c]=999999.0
        transformer=prep.make_preprocessor(schema=SCHEMA)
        with self.assertRaises(NotFittedError): check_is_fitted(transformer)
        transformer.fit(train)
        scaler=transformer.named_transformers_['numeric']
        np.testing.assert_array_equal(scaler.mean_,np.ones(5))
        before=scaler.mean_.copy()
        values=transformer.transform(extreme)
        np.testing.assert_array_equal(scaler.mean_,before)
        names=transformer.get_feature_names_out().tolist()
        self.assertFalse(any('pickup_count' in c or 'quality_flag' in c for c in names))
        tree=prep.make_preprocessor(family='tree',schema=SCHEMA).fit(train)
        np.testing.assert_array_equal(tree.transform(extreme)[:,-5:],np.full((2,5),999999.0))

    def test_factory_pipeline_is_fresh_and_F0_has_no_scaler(self):
        one=prep.make_preprocessor(schema=SCHEMA); two=prep.make_preprocessor(schema=SCHEMA)
        self.assertIsNot(one,two)
        base=DummyRegressor().fit([[1],[2]],[1,2])
        pipeline=prep.make_model_pipeline(base,schema=SCHEMA)
        with self.assertRaises(NotFittedError): check_is_fitted(pipeline.named_steps['model'])
        with self.assertRaises(NotFittedError): check_is_fitted(pipeline.named_steps['preprocess'])
        train=fixture().head(4)
        pipeline.fit(train,train.pickup_count)
        self.assertEqual(len(pipeline.predict(train)),4)
        f0=prep.make_preprocessor('F0',schema=SCHEMA).fit(train)
        self.assertNotIn('numeric',f0.named_transformers_)


if __name__=='__main__':
    unittest.main(verbosity=2)

# ĐẦU VÀO: schema bước 4, code bước 5 và dữ liệu giả hai vùng.
# ĐẦU RA: unittest trên màn hình, các file thử trong thư mục tạm tự dọn.
# DÙNG TIẾP: kiểm tra trước khi bàn giao cho bốn người chạy mô hình và CV.
