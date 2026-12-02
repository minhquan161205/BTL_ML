"""Kiểm thử bước 1–2 bằng dữ liệu giả lập, không sửa dữ liệu taxi thật.

Chạy: python Chuan_bi_chung/07_Kiem_tra_va_ban_giao/test_buoc_1_2.py
Kiểm tra thiếu file, file rỗng, mã vùng lỗi, DST, số dòng cách ly qua nhiều lô,
không xóa chuyến trùng thời gian/vùng và phân biệt giờ 0 với giờ thiếu nguồn.
"""
from pathlib import Path
import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SHARED = Path(__file__).resolve().parents[1]


def load(name, path):
    # Nạp module theo đường dẫn vì tên thư mục bước bắt đầu bằng chữ số.
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


audit_module = load('audit_raw', SHARED/'01_Kiem_tra_du_lieu/audit_raw_data.py')
clean_module = load('prepare_hourly', SHARED/'02_Lam_sach_du_lieu/prepare_hourly.py')


def fixture(root):
    # Dùng mã vùng dạng chuỗi để thử cả ép kiểu và chuỗi không phải số.
    for service in ('yellow', 'green'):
        directory = root/f'data_{service}'
        directory.mkdir()
        pickup = ('tpep' if service == 'yellow' else 'lpep') + '_pickup_datetime'
        for month in range(1, 7):
            pairs = [(f'2023-{month:02}-01 10:15', '1')] if service == 'yellow' else []
            if service == 'yellow' and month == 1:
                pairs = [('2023-01-01 10:15', z) for z in ['1','1',None,'0','264','1.5','inf','abc']]
                pairs += [(None, '1'), ('2023-02-01 00:01', '1')]
            if service == 'yellow' and month == 2:
                pairs = []
            if service == 'yellow' and month == 3:
                pairs += [('2023-03-12 02:15', '1'), ('2023-03-12 03:15', '1')]
            if service == 'green' and month == 1:
                pairs = [('2023-01-01 10:15', '265')]
            table = pa.table({pickup:pa.array([pd.Timestamp(t) if t else None for t,z in pairs], type=pa.timestamp('us')),
                              'PULocationID':pa.array([z for t,z in pairs], type=pa.string()),
                              'fare_amount':pa.array([-1.0]*len(pairs),type=pa.float64())})
            pq.write_table(table, directory/f'{service}_tripdata_2023-{month:02}.parquet')


class ReviewTests(unittest.TestCase):
    def test_edge_cases_and_reconciliation(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            fixture(root)
            audit_out = root/'Chuan_bi_chung/01_Kiem_tra_du_lieu/Ket_qua'
            result = audit_module.audit(root, audit_out)
            self.assertEqual(result['status'], 'completed')
            summary = pd.read_csv(audit_out/'file_summary.csv')
            jan = summary.loc[summary.service.eq('yellow') & summary.month.eq(1)].iloc[0]
            self.assertEqual(jan.valid_time_zone_in_month, 2)
            self.assertEqual(jan.pickup_zone_missing, 1)
            self.assertEqual(jan.pickup_zone_invalid, 4)
            self.assertEqual(jan.pickup_outside_file_month, 1)
            self.assertEqual(len(pd.read_csv(audit_out/'read_errors.csv')), 0)
            columns = pd.read_csv(audit_out/'column_quality.csv')
            self.assertTrue(columns.loc[columns.service.eq('yellow') & columns.month.eq(2),'null_pct'].isna().all())
            out = root/'clean'
            clean_module.prepare(root, out, batch_size=2)
            logs = pd.read_csv(out/'cleaning_log.csv')
            self.assertTrue(logs.raw_rows.eq(logs.kept_rows + logs.quarantined_rows).all())
            yellow = pd.read_parquet(out/'yellow_hourly.parquet')
            green = pd.read_parquet(out/'green_hourly.parquet')
            self.assertEqual(int(yellow.pickup_count.sum()), 7)
            self.assertEqual(int(green.pickup_count.sum()), 0)
            self.assertTrue(yellow.pickup_count.dropna().ge(0).all())
            self.assertTrue(green.loc[green.quality_flag.eq('missing_source_evidence'),'pickup_count'].isna().all())
            # Giờ có chuyến mã 265 vẫn chứng minh nguồn đang có bản ghi;
            # không có chuyến vùng xác định thì điền 0 theo giả định đã công bố.
            green_hour = green.target_hour.eq(pd.Timestamp('2023-01-01 10:00',tz=clean_module.TZ))
            self.assertTrue(green.loc[green_hour,'pickup_count'].eq(0).all())
            jan_hour = yellow.zone_id.eq(1) & yellow.target_hour.eq(pd.Timestamp('2023-01-01 10:00',tz=clean_module.TZ))
            self.assertEqual(int(yellow.loc[jan_hour,'pickup_count'].iloc[0]), 2)
            one = yellow.loc[yellow.zone_id.eq(1), 'target_hour']
            self.assertEqual(int(one.dt.strftime('%Y-%m-%d').eq('2023-03-12').sum()), 23)
            self.assertTrue(one.dt.tz_convert('UTC').diff().dropna().eq(pd.Timedelta(hours=1)).all())
            q = pd.read_parquet(out/'quarantine/yellow_tripdata_2023-01.parquet')
            self.assertEqual(q.audit_source_row_number.tolist(), list(range(3,11)))
            self.assertEqual(q.audit_primary_reason.iloc[-1], 'outside_source_month')
            self.assertIn('fare_amount', q.columns)
            self.assertEqual(json.loads((out/'processing_policy.json').read_text())['preserve_raw'], True)

    def test_missing_file_and_output_guards(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            result = audit_module.audit(root, root/'audit')
            self.assertEqual(result['status'], 'incomplete')
            self.assertEqual(len(result['errors']), 12)
            with self.assertRaises(FileNotFoundError):
                clean_module.prepare(root, root/'clean')
            self.assertFalse((root/'clean').exists())
            for fn in (audit_module.audit, clean_module.prepare):
                with self.assertRaises(ValueError):
                    fn(root, root/'data_yellow/quarantine')
                with self.assertRaises(ValueError):
                    fn(root, root)


if __name__ == '__main__':
    unittest.main(verbosity=2)

# ĐẦU VÀO: các module bước 1–2 và dữ liệu giả sinh trong thư mục tạm.
# ĐẦU RA: kết quả unittest trên màn hình; thư mục tạm tự dọn sau khi chạy.
# DÙNG TIẾP: chạy lại khi sửa code bước 1–2 để phát hiện lỗi hồi quy trước bước 3.
