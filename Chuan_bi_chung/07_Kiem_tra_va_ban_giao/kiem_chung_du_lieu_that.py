"""Chạy lại bước 1–2, đối chiếu kết quả cũ và SHA-256 của dữ liệu gốc.

Mỗi bước được chạy tuần tự. Kết quả chi tiết ghi tại Ket_qua/ra_soat_buoc_1_2.json.
Thao tác này tạo lại kết quả bước 1–2, không sửa nguồn data_yellow/data_green.
"""
from pathlib import Path
import hashlib
import importlib.util
import json
from datetime import datetime, timezone
import pandas as pd

SHARED = Path(__file__).resolve().parents[1]
ROOT = SHARED.parent


def load(name, path):
    # Nạp code hiện tại, không dùng bản copy cũ trong các file ZIP.
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source_hashes():
    # Đọc từng khối 1 MB: có thể kiểm tra toàn bộ file mà không tải hết vào RAM.
    result = {}
    for service in ('yellow', 'green'):
        for month in range(1, 7):
            path = ROOT/f'data_{service}/{service}_tripdata_2023-{month:02}.parquet'
            with path.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            result[str(path.relative_to(ROOT))] = digest
    return result


def main():
    destination = Path(__file__).resolve().parent/'Ket_qua'
    destination.mkdir(exist_ok=True)
    audit_path = SHARED/'01_Kiem_tra_du_lieu/Ket_qua'
    clean_path = SHARED/'02_Lam_sach_du_lieu/Ket_qua'
    previous_audit = pd.read_csv(audit_path/'file_summary.csv')
    previous_clean = pd.read_csv(clean_path/'service_summary.csv')
    before = source_hashes()
    audit = load('audit_review', SHARED/'01_Kiem_tra_du_lieu/audit_raw_data.py')
    result = audit.audit(ROOT, audit_path)
    if result['status'] != 'completed':
        raise RuntimeError('Audit incomplete; do not proceed to cleaning')
    load('clean_review', SHARED/'02_Lam_sach_du_lieu/prepare_hourly.py').prepare(ROOT, clean_path)
    current_audit = pd.read_csv(audit_path/'file_summary.csv')
    current_clean = pd.read_csv(clean_path/'service_summary.csv')
    # Toàn bộ cột thống kê file phải giữ nguyên; kích thước output Parquet có thể
    # thay đổi do nén/thư viện nên không dùng output_bytes làm tiêu chí số liệu.
    pd.testing.assert_frame_equal(previous_audit, current_audit)
    pd.testing.assert_frame_equal(previous_clean.drop(columns='output_bytes'), current_clean.drop(columns='output_bytes'))
    checks = {}
    for service in ('yellow', 'green'):
        df = pd.read_parquet(clean_path/f'{service}_hourly.parquet')
        assert not df.duplicated(['service_type','zone_id','target_hour']).any()
        assert df.pickup_count.notna().all()
        assert df.pickup_count.ge(0).all()
        one = df.loc[df.zone_id.eq(1), 'target_hour']
        assert one.dt.tz_convert('UTC').diff().dropna().eq(pd.Timedelta(hours=1)).all()
        assert one.dt.strftime('%Y-%m-%d').eq('2023-03-12').sum() == 23
        checks[service] = dict(rows=len(df), trips=int(df.pickup_count.sum()), timezone=str(one.dt.tz))
    after = source_hashes()
    assert before == after, 'Raw file bytes changed'
    receipt = dict(created_utc=datetime.now(timezone.utc).isoformat(), status='passed',
                   raw_files_sha256=after, raw_bytes_unchanged=True,
                   audit_statistics_unchanged=True, cleaning_statistics_unchanged=True,
                   output_checks=checks)
    (destination/'ra_soat_buoc_1_2.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    print('PASSED: audit/cleaning statistics unchanged, all 12 raw SHA-256 unchanged, output/DST checks passed.')


if __name__ == '__main__':
    main()

# ĐẦU VÀO: 12 nguồn gốc; code và kết quả cũ của bước 1–2 để so sánh.
# ĐẦU RA: kết quả bước 1–2 được tạo lại; Ket_qua/ra_soat_buoc_1_2.json ghi chứng cứ.
# DÙNG TIẾP: chứng minh việc sửa lỗi biên không làm đổi số liệu thật trước bước 3.
