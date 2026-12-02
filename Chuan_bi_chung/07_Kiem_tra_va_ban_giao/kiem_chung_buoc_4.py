"""Đối chiếu đặc trưng với lịch sử số đếm thực ở các mốc trước/sau DST và cuối kỳ."""
from pathlib import Path
import hashlib
import json
from datetime import datetime, timezone
import pandas as pd


def main():
    shared=Path(__file__).resolve().parents[1]
    out=shared/'04_Tao_dac_trung/Ket_qua'
    schema=json.loads((out/'feature_schema.json').read_text(encoding='utf-8'))
    checks={}
    for service in ['yellow','green']:
        source=shared/f'03_Chon_khu_vuc/Ket_qua/{service}_selected_hourly.parquet'
        with source.open('rb') as stream:
            digest=hashlib.file_digest(stream,'sha256').hexdigest()
        info=next(r for r in schema['services'] if r['service_type']==service)
        assert digest==info['source_sha256']
        hourly=pd.read_parquet(source)
        all_rows=pd.read_parquet(out/f'{service}_features_all.parquet')
        ready=pd.read_parquet(out/f'{service}_features_ready.parquet')
        pd.testing.assert_frame_equal(ready,all_rows.loc[all_rows.sample_usable].reset_index(drop=True))
        assert len(ready)==41750 and ready[schema['feature_groups']['F1']].notna().all().all()
        assert not set(schema['feature_groups']['F1']) & set(schema['forbidden_features'])
        examples=[]
        for zone,group in hourly.groupby('zone_id',observed=True):
            series=group.set_index('target_hour').pickup_count.sort_index()
            times=[series.index[168],pd.Timestamp('2023-03-12 03:00',tz=schema['timezone']),
                   pd.Timestamp('2023-03-13 02:00',tz=schema['timezone']),
                   pd.Timestamp('2023-06-15 17:00',tz=schema['timezone'])]
            for t in times:
                row=ready.loc[ready.zone_id.eq(zone) & ready.target_hour.eq(t)].iloc[0]
                for n in [1,2,24,168]:
                    assert row[f'lag_{n}']==series.loc[t-pd.Timedelta(hours=n)]
                # Cắt khoảng thời gian trực tiếp để đối chiếu độc lập với rolling/shift.
                past=series.loc[(series.index>=t-pd.Timedelta(hours=24)) & (series.index<t)]
                assert len(past)==24 and abs(row.rolling_mean_24-float(past.mean()))<1e-9
                assert row.pickup_count==series.loc[t]
                examples.append(dict(zone_id=int(zone),target_hour=str(t),lag_1=float(row.lag_1),
                                     rolling_mean_24=float(row.rolling_mean_24)))
        checks[service]=dict(rows=len(ready),verified_real_samples=len(examples),examples=examples,
                             input_hash_matches=True)
    target=Path(__file__).resolve().parent/'Ket_qua/kiem_chung_buoc_4.json'
    target.write_text(json.dumps(dict(status='passed',created_utc=datetime.now(timezone.utc).isoformat(),
                                      checks=checks),ensure_ascii=False,indent=2),encoding='utf-8')
    print('PASSED: 80 real sample checks, source hashes, schema/no forbidden X, ready rows and lag/rolling reconciliation.')


if __name__=='__main__':
    main()

# ĐẦU VÀO: bảng selected_hourly bước 3, features_all/ready và schema bước 4.
# ĐẦU RA: Ket_qua/kiem_chung_buoc_4.json lưu kết quả và các ví dụ đã đối chiếu.
# DÙNG TIẾP: chứng cứ trước khi chia tập và tạo pipeline tiền xử lý ở bước 5.
