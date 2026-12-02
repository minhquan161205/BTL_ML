"""Kiểm thử đặc trưng: tính tay, không rò rỉ, không trộn vùng/dịch vụ và DST.

Chạy: python Chuan_bi_chung/07_Kiem_tra_va_ban_giao/test_buoc_4.py
"""
from pathlib import Path
import importlib.util
import unittest
import tempfile
import json
import pandas as pd

path=Path(__file__).resolve().parents[1]/'04_Tao_dac_trung/build_features.py'
spec=importlib.util.spec_from_file_location('feature_module',path)
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def fixture():
    # Bắt đầu trước DST; nhãn tăng theo vị trí giờ, mỗi vùng/dịch vụ có độ lệch riêng.
    hours=pd.date_range('2023-03-06',periods=200,freq='h',tz=module.TZ)
    rows=[]
    for service,base in [('yellow',0),('green',10000)]:
        for zone in [1,2]:
            rows.append(pd.DataFrame(dict(service_type=service,zone_id=zone,target_hour=hours,
                                           pickup_count=[base+zone*1000+i for i in range(200)],
                                           quality_flag='observed_pickups')))
    return pd.concat(rows,ignore_index=True)


class FeatureTests(unittest.TestCase):
    def test_zero_counts_are_real_history_not_missing(self):
        data=fixture()
        data['pickup_count']=0
        data['quality_flag']='assumed_zero_source_complete'
        out=module.build_features(data)
        ready=out.loc[out.sample_usable]
        self.assertEqual(len(ready),4*32)
        self.assertTrue(ready[module.NUMERIC].eq(0).all().all())

    def test_timezone_units_and_input_not_modified(self):
        data=fixture()
        original=data.copy(deep=True)
        expected=module.build_features(data)
        pd.testing.assert_frame_equal(data,original)
        converted=data.copy()
        converted['target_hour']=converted.target_hour.dt.tz_convert('UTC').dt.as_unit('us')
        actual=module.build_features(converted)
        pd.testing.assert_frame_equal(actual[module.FEATURE_GROUPS['F1']],expected[module.FEATURE_GROUPS['F1']])
        self.assertEqual(str(actual.target_hour.dt.tz),module.TZ)

    def test_invalid_values_and_schema(self):
        for col,value in [('pickup_count',-1),('pickup_count',1.5),('pickup_count',float('inf')),
                          ('pickup_count',2**54),('zone_id',264),('zone_id',None),
                          ('quality_flag','wrong_flag')]:
            data=fixture()
            if col=='pickup_count': data[col]=data[col].astype(float)
            data.loc[0,col]=value
            with self.subTest(col=col,value=value), self.assertRaises(ValueError):
                module.build_features(data)
        with self.assertRaises(ValueError):
            module.build_features(fixture().drop(columns='pickup_count'))
        with self.assertRaises(ValueError):
            module.build_features(fixture().iloc[:0])
        data=fixture()
        data['target_hour']=data.target_hour.dt.tz_localize(None)
        with self.assertRaises(ValueError): module.build_features(data)
        data=fixture()
        data['target_hour']+=pd.Timedelta(minutes=30)
        with self.assertRaises(ValueError): module.build_features(data)

    def test_exclusion_reasons_and_nullable_labels(self):
        data=fixture()
        data['pickup_count']=data.pickup_count.astype('Int64')
        first=data.target_hour.min()
        last=data.target_hour.max()
        mask=data.target_hour.isin([first,last])
        data.loc[mask,'pickup_count']=pd.NA
        data.loc[mask,'quality_flag']='missing_source_evidence'
        out=module.build_features(data)
        excluded=module.exclusion_details(out)
        self.assertTrue(excluded.loc[excluded.target_hour.eq(first),'exclusion_reason'].eq('missing_history_and_target').all())
        self.assertTrue(excluded.loc[excluded.target_hour.eq(last),'exclusion_reason'].eq('missing_target').all())
        self.assertTrue(excluded.loc[excluded.target_hour.eq(last),'history_ready'].all())

    def test_bad_metadata_and_missing_green_write_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp); inputs=base/'input'; outputs=base/'output'
            inputs.mkdir()
            hours=pd.date_range('2023-01-01','2023-07-01',freq='h',inclusive='left',tz=module.TZ)
            data=pd.DataFrame(dict(service_type='yellow',zone_id=1,target_hour=hours,
                                   pickup_count=1,quality_flag='observed_pickups'))
            data.to_parquet(inputs/'yellow_selected_hourly.parquet',index=False)
            policy=dict(status='completed',timezone=module.TZ,services={
                'yellow':dict(selected_zone_ids=[1,1],selected_count=2,selected_hourly_rows=len(data))})
            meta=inputs/'selected_zones.json'
            meta.write_text(json.dumps(policy),encoding='utf-8')
            with self.assertRaises(ValueError): module.create_feature_files(inputs,outputs)
            self.assertFalse(outputs.exists())
            policy['services']['yellow'].update(selected_zone_ids=[1],selected_count=1)
            meta.write_text(json.dumps(policy),encoding='utf-8')
            with self.assertRaises(FileNotFoundError): module.create_feature_files(inputs,outputs)
            self.assertFalse(outputs.exists())
            # Bổ sung Green hợp lệ để kiểm thử cả đường ghi/đọc, không chỉ lỗi đầu vào.
            green=data.copy(); green['service_type']='green'
            green.to_parquet(inputs/'green_selected_hourly.parquet',index=False)
            policy['services']['green']=dict(selected_zone_ids=[1],selected_count=1,selected_hourly_rows=len(green))
            meta.write_text(json.dumps(policy),encoding='utf-8')
            result=module.create_feature_files(inputs,outputs)
            self.assertEqual(result['status'],'completed')
            for service in ['yellow','green']:
                excluded=pd.read_parquet(outputs/f'{service}_excluded_samples.parquet')
                self.assertEqual(len(excluded),168)
                self.assertTrue(excluded.exclusion_reason.eq('missing_history').all())

    def test_manual_lags_and_groups(self):
        # Đảo thứ tự đầu vào để đảm bảo hàm tự sắp xếp, không shift theo thứ tự đọc file.
        out=module.build_features(fixture().sample(frac=1,random_state=42))
        for (service,zone),group in out.groupby(['service_type','zone_id']):
            self.assertEqual(int(group.sample_usable.sum()),32)
            row=group.iloc[168]
            base=(0 if service=='yellow' else 10000)+zone*1000
            self.assertEqual(row.lag_1,base+167)
            self.assertEqual(row.lag_2,base+166)
            self.assertEqual(row.lag_24,base+144)
            self.assertEqual(row.lag_168,base)
            self.assertEqual(row.rolling_mean_24,base+(144+167)/2)

    def test_current_and_future_labels_do_not_change_current_features(self):
        data=fixture()
        reference=module.build_features(data)
        t=data.target_hour.iloc[180]
        changed=data.copy()
        changed.loc[changed.target_hour.ge(t),'pickup_count'] += 999999
        transformed=module.build_features(changed)
        before=reference.loc[reference.target_hour.le(t),module.KEYS+module.FEATURE_GROUPS['F1']].copy()
        after=transformed.loc[transformed.target_hour.le(t),module.KEYS+module.FEATURE_GROUPS['F1']].copy()
        pd.testing.assert_frame_equal(before,after)

    def test_unknown_target_can_be_predicted(self):
        data=fixture()
        t=data.target_hour.max()
        data.loc[data.target_hour.eq(t),'pickup_count']=float('nan')
        data.loc[data.target_hour.eq(t),'quality_flag']='missing_source_evidence'
        out=module.build_features(data)
        last=out.loc[out.target_hour.eq(t)]
        self.assertTrue(last.history_ready.all())
        self.assertFalse(last.sample_usable.any())

    def test_missing_history_stays_missing_and_grid_gaps_fail(self):
        data=fixture()
        history_time=data.target_hour.iloc[179]
        mask=data.service_type.eq('yellow') & data.zone_id.eq(1) & data.target_hour.eq(history_time)
        data.loc[mask,'pickup_count']=float('nan')
        data.loc[mask,'quality_flag']='missing_source_evidence'
        out=module.build_features(data)
        row=out.loc[out.service_type.eq('yellow') & out.zone_id.eq(1) & out.target_hour.eq(data.target_hour.iloc[180])].iloc[0]
        self.assertTrue(pd.isna(row.lag_1))
        self.assertTrue(pd.isna(row.rolling_mean_24))
        self.assertFalse(row.history_ready)
        with self.assertRaises(ValueError):
            module.build_features(data.loc[~mask])
        with self.assertRaises(ValueError):
            module.build_features(pd.concat([data,data.iloc[[0]]],ignore_index=True))

    def test_dst_lag_means_elapsed_hours(self):
        data=fixture()
        out=module.build_features(data)
        t=pd.Timestamp('2023-03-13 02:00',tz=module.TZ)
        self.assertEqual((t-pd.Timedelta(hours=24)).hour,1)
        row=out.loc[out.service_type.eq('yellow') & out.zone_id.eq(1) & out.target_hour.eq(t)].iloc[0]
        original=data.loc[data.service_type.eq('yellow') & data.zone_id.eq(1) & data.target_hour.eq(t-pd.Timedelta(hours=24))]
        self.assertEqual(row.lag_24,original.pickup_count.iloc[0])
        self.assertEqual(row.hour,2)
        self.assertEqual(row.day_of_week,0)  # 13/03/2023 là thứ Hai.


if __name__=='__main__':
    unittest.main(verbosity=2)

# ĐẦU VÀO: dữ liệu giả 200 giờ × 2 vùng × 2 dịch vụ, có đi qua mốc DST.
# ĐẦU RA: kết quả unittest trên màn hình; không sửa dữ liệu thật.
# DÙNG TIẾP: kiểm tra code đặc trưng trước khi tạo pipeline train/app ở bước 5.
