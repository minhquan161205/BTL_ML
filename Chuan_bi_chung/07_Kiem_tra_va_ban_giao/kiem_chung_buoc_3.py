"""Kiểm chứng bước 3 trên dữ liệu thật sau rà soát.

Chạy lại bước 3 rồi so danh sách, thống kê và bảng giờ với bản trước sửa;
đối chiếu chính xác với tập con bước 2 và hash đầu vào trước/sau.
"""
from pathlib import Path
import importlib.util
import hashlib
import json
from datetime import datetime, timezone
import pandas as pd

SHARED = Path(__file__).resolve().parents[1]


def main():
    source_dir=SHARED/'02_Lam_sach_du_lieu/Ket_qua'
    out=SHARED/'03_Chon_khu_vuc/Ket_qua'
    previous=json.loads((out/'selected_zones.json').read_text(encoding='utf-8'))
    hashes={}
    tables={}
    stats={}
    for service in ('yellow','green'):
        with (source_dir/f'{service}_hourly.parquet').open('rb') as stream:
            hashes[service]=hashlib.file_digest(stream,'sha256').hexdigest()
        tables[service]=pd.read_parquet(out/f'{service}_selected_hourly.parquet')
        stats[service]=pd.read_csv(out/f'{service}_january_zone_statistics.csv')
    path=SHARED/'03_Chon_khu_vuc/select_zones.py'
    spec=importlib.util.spec_from_file_location('review_select',path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    current=module.select_zones(source_dir,out)
    checks={}
    for service in ('yellow','green'):
        # Không thay phạm vi đã chốt: JSON, CSV và Parquet phải đồng bộ.
        ids=current['services'][service]['selected_zone_ids']
        assert ids==previous['services'][service]['selected_zone_ids']
        actual=pd.read_parquet(out/f'{service}_selected_hourly.parquet')
        pd.testing.assert_frame_equal(actual,tables[service])
        current_stats=pd.read_csv(out/f'{service}_january_zone_statistics.csv')
        pd.testing.assert_frame_equal(current_stats,stats[service])
        selected_csv=pd.read_csv(out/f'{service}_selected_zones.csv')
        assert selected_csv.zone_id.tolist()==ids
        expected=pd.read_parquet(source_dir/f'{service}_hourly.parquet')
        expected=expected.loc[expected.zone_id.isin(ids)].sort_values(['zone_id','target_hour']).reset_index(drop=True)
        pd.testing.assert_frame_equal(actual,expected)
        with (source_dir/f'{service}_hourly.parquet').open('rb') as stream:
            assert hashlib.file_digest(stream,'sha256').hexdigest()==hashes[service]
        assert len(actual)==43430 and actual.groupby('zone_id').size().eq(4343).all()
        checks[service]=dict(ids=ids,rows=len(actual),january_statistics_unchanged=True,
                             selected_table_unchanged=True,exact_step_2_subset=True,
                             input_sha256=hashes[service])
    receipt=dict(created_utc=datetime.now(timezone.utc).isoformat(),status='passed',services=checks)
    target=Path(__file__).resolve().parent/'Ket_qua/ra_soat_buoc_3.json'
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    print('PASSED: selection, CSV/JSON/Parquet consistency, exact step-2 subset, original input hashes and statistics unchanged.')


if __name__=='__main__':
    main()

# ĐẦU VÀO: hai bảng hourly bước 2, kết quả bước 3 trước sửa và select_zones.py.
# ĐẦU RA: tạo lại kết quả bước 3; Ket_qua/ra_soat_buoc_3.json ghi bằng chứng.
# DÙNG TIẾP: xác nhận danh sách vùng và dữ liệu đầu vào cho bước 4 không thay đổi.
