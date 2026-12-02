"""Kiểm thử chọn vùng: chỉ dùng tháng 1, điều kiện chất lượng và thứ tự ổn định.

Đầu vào: dữ liệu giả sinh trong RAM và module select_zones của bước 3.
Đầu ra: kết quả unittest trên màn hình; không thay dữ liệu thật.
Dùng tiếp: chạy khi sửa quy tắc chọn vùng trước khi tạo đặc trưng ở bước 4.
"""
from pathlib import Path
import importlib.util
import unittest
import tempfile
import pandas as pd

path = Path(__file__).resolve().parents[1]/'03_Chon_khu_vuc/select_zones.py'
spec = importlib.util.spec_from_file_location('zone_selection', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def fixture():
    # Hai vùng có số lượt tháng 1 bằng nhau để kiểm tra cách xử lý đồng hạng.
    hours = pd.date_range('2023-01-01', '2023-02-02',freq='h',inclusive='left',tz=module.TZ)
    return pd.concat([pd.DataFrame(dict(service_type='yellow',zone_id=z,target_hour=hours,
                                       pickup_count=1,quality_flag='observed_pickups')) for z in [2,1]],ignore_index=True)


class ZoneTests(unittest.TestCase):
    def test_bad_rules_and_counts(self):
        for key,value in [('max_zones',0),('max_zones',-1),('max_zones',True),
                          ('min_active_days',32),('max_zero_hour_fraction',1.1),
                          ('min_mean_pickups_per_hour',float('nan')),('require_full_january',False)]:
            with self.subTest(key=key,value=value), self.assertRaises(ValueError):
                module.rank_january(fixture(),dict(module.RULES,**{key:value}))
        for value in [-1.0,0.5,float('inf')]:
            data=fixture()
            data['pickup_count']=data.pickup_count.astype(float)
            data.loc[0,'pickup_count']=value
            with self.subTest(count=value), self.assertRaises(ValueError):
                module.rank_january(data)

    def test_real_hour_boundaries_and_zone_codes(self):
        data=fixture()
        data.loc[data.zone_id.eq(2),'target_hour'] += pd.Timedelta(minutes=30)
        stats,ids=module.rank_january(data)
        self.assertEqual(ids,[1])
        self.assertIn('incomplete_january',stats.loc[stats.zone_id.eq(2),'rejection_reasons'].iloc[0])
        for value in [264,None]:
            data=fixture()
            data.loc[0,'zone_id']=value
            with self.assertRaises(ValueError):
                module.rank_january(data)

    def test_timezone_units_and_exact_thresholds(self):
        data=fixture()
        base_stats,base_ids=module.rank_january(data)
        data['target_hour']=data.target_hour.dt.tz_convert('UTC').dt.as_unit('us')
        stats,ids=module.rank_january(data)
        pd.testing.assert_frame_equal(stats,base_stats)
        self.assertEqual(ids,base_ids)
        # Đúng biên: 50% giờ 0, trung bình 1 lượt, vẫn đủ 31 ngày hoạt động.
        data=fixture()
        jan=data.target_hour.dt.month.eq(1)
        zero=jan & data.target_hour.dt.hour.mod(2).eq(0)
        data.loc[jan,'pickup_count']=2
        data.loc[zero,'pickup_count']=0
        data.loc[zero,'quality_flag']='assumed_zero_source_complete'
        stats,ids=module.rank_january(data)
        self.assertEqual(ids,[1,2])
        self.assertTrue(stats.zero_hour_fraction.eq(0.5).all())
        self.assertTrue(stats.mean_pickups_per_hour.eq(1).all())
        # Biên 28 ngày đạt, 27 ngày không đạt (vùng 1 vẫn đạt để hàm trả thống kê).
        data=fixture()
        for zone,cutoff in [(1,28),(2,27)]:
            scope=data.zone_id.eq(zone) & data.target_hour.dt.month.eq(1)
            data.loc[scope,'pickup_count']=2
            inactive=scope & data.target_hour.dt.day.gt(cutoff)
            data.loc[inactive,'pickup_count']=0
            data.loc[inactive,'quality_flag']='assumed_zero_source_complete'
        stats,ids=module.rank_january(data)
        self.assertEqual(ids,[1])

    def test_missing_green_writes_no_yellow(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp); inputs=folder/'input'; outputs=folder/'output'
            inputs.mkdir()
            hours=pd.date_range(module.JAN_START,module.PERIOD_END,freq='h',inclusive='left')
            data=pd.DataFrame(dict(service_type='yellow',zone_id=1,target_hour=hours,
                                   pickup_count=1,quality_flag='observed_pickups'))
            data.to_parquet(inputs/'yellow_hourly.parquet',index=False)
            with self.assertRaises(FileNotFoundError):
                module.select_zones(inputs,outputs)
            self.assertFalse(outputs.exists())

    def test_only_january_and_tie_break(self):
        data = fixture()
        rules = dict(module.RULES, max_zones=1)
        stats, ids = module.rank_january(data, rules)
        self.assertEqual(ids, [1])
        self.assertEqual(stats.total_pickups.tolist(), [744,744])
        # Thay đổi mạnh dữ liệu tháng 2 không được đổi thống kê/danh sách chọn.
        mutated = data.copy()
        mutated.loc[mutated.target_hour.dt.month.eq(2) & mutated.zone_id.eq(2),'pickup_count'] = 999999999
        changed, changed_ids = module.rank_january(mutated, rules)
        pd.testing.assert_frame_equal(stats, changed)
        self.assertEqual(ids, changed_ids)

    def test_incomplete_and_sparse_zones(self):
        data = fixture()
        # Vùng 2 thiếu một giờ tháng 1, dù còn nhiều lượt vẫn không đạt đầy đủ.
        data = data.drop(data.loc[data.zone_id.eq(2) & data.target_hour.dt.month.eq(1)].index[0])
        stats, ids = module.rank_january(data)
        self.assertEqual(ids, [1])
        self.assertIn('incomplete_january',stats.loc[stats.zone_id.eq(2),'rejection_reasons'].iloc[0])
        data.loc[data.zone_id.eq(1), 'pickup_count'] = 0
        with self.assertRaises(ValueError):
            module.rank_january(data)

    def test_duplicate_and_missing_source(self):
        data = fixture()
        with self.assertRaises(ValueError):
            module.rank_january(pd.concat([data,data.iloc[[0]]],ignore_index=True))
        # Cờ không đủ bằng chứng nguồn khiến vùng bị loại dù số đếm không-null.
        data.loc[data.zone_id.eq(2),'quality_flag'] = 'missing_source_evidence'
        stats, ids = module.rank_january(data)
        self.assertEqual(ids,[1])


if __name__ == '__main__':
    unittest.main(verbosity=2)

# Các ca kiểm thử không cần tải dữ liệu và không sửa danh sách vùng đã lưu.
