"""TỔNG KIỂM TRA LUỒNG BƯỚC 1–4, TỪ FILE GỐC ĐẾN FEATURES_READY.

Chạy: python Chuan_bi_chung/07_Kiem_tra_va_ban_giao/tong_kiem_tra_buoc_1_den_4.py
Tái tạo kết quả tuần tự, đối chiếu với bản đang có; không sửa file nguồn.
Có log từng lệnh và JSON tổng hợp trong Ket_qua/Tong_kiem_tra/.
"""
from pathlib import Path
import argparse
import subprocess
import sys
import json
import hashlib
from datetime import datetime, timezone
import pandas as pd
import numpy as np
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
SHARED=HERE.parent
ROOT=SHARED.parent
TZ='America/New_York'


def run(command, name, output):
    """Chạy tuần tự, lưu stdout/stderr, dừng nếu một bước báo lỗi."""
    print(f'Running: {name}',flush=True)
    result=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,encoding='utf-8')
    log=result.stdout+'\n'+result.stderr
    (output/f'{name}.log').write_text(log,encoding='utf-8')
    if result.returncode:
        raise RuntimeError(f'{name} failed; see {name}.log')
    print(f'PASS: {name}',flush=True)
    return log


def source_hashes():
    result={}
    for service in ['yellow','green']:
        for month in range(1,7):
            source=ROOT/f'data_{service}/{service}_tripdata_2023-{month:02}.parquet'
            with source.open('rb') as stream:
                result[str(source.relative_to(ROOT))]=hashlib.file_digest(stream,'sha256').hexdigest()
    return result


def main(skip_tests=False):
    output=HERE/'Ket_qua/Tong_kiem_tra'
    output.mkdir(parents=True,exist_ok=True)
    # Lưu trạng thái ngay đầu: nếu dừng giữa chừng, không nhầm JSON cũ là lần chạy mới.
    receipt=dict(status='running',started_utc=datetime.now(timezone.utc).isoformat(),
                 stage='initializing')
    report=output/'tong_kiem_tra.json'
    report.write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    try:
        before_hashes=source_hashes()
        fdir=SHARED/'04_Tao_dac_trung/Ket_qua'
        snapshots={(s,k):pd.read_parquet(fdir/f'{s}_{k}.parquet')
                   for s in ['yellow','green'] for k in ['features_all','features_ready']}
        if not skip_tests:
            # Chỉ chọn test bước 1–4: thêm test bước 5 sau này không làm đổi phạm vi
            # và số ca của lệnh tổng kiểm tra lịch sử này.
            modules=[f'Chuan_bi_chung.07_Kiem_tra_va_ban_giao.{name}' for name in
                     ['test_buoc_1_2','test_buoc_3','test_buoc_4']]
            test_log=run([sys.executable,'-X','utf8','-m','unittest','-v',*modules],'01_unit_tests',output)
            if 'Ran 19 tests' not in test_log or '\nOK' not in test_log:
                raise RuntimeError('Unexpected test count/result; inspect unit test log')
        # Các chương trình kiểm chứng chạy lại mã nguồn hiện tại và so kết quả trước đó.
        run([sys.executable,'-X','utf8',str(HERE/'kiem_chung_du_lieu_that.py')],'02_steps_1_2',output)
        run([sys.executable,'-X','utf8',str(HERE/'kiem_chung_buoc_3.py')],'03_step_3',output)
        run([sys.executable,'-X','utf8',str(SHARED/'04_Tao_dac_trung/build_features.py')],'04_step_4',output)
        run([sys.executable,'-X','utf8',str(HERE/'kiem_chung_buoc_4.py')],'05_step_4_samples',output)
        audit=pd.read_csv(SHARED/'01_Kiem_tra_du_lieu/Ket_qua/file_summary.csv')
        clean=SHARED/'02_Lam_sach_du_lieu/Ket_qua'
        log=pd.read_csv(clean/'cleaning_log.csv')
        policy=json.loads((SHARED/'03_Chon_khu_vuc/Ket_qua/selected_zones.json').read_text(encoding='utf-8'))
        schema=json.loads((fdir/'feature_schema.json').read_text(encoding='utf-8'))
        assert len(audit)==12 and len(log)==12
        assert log.raw_rows.eq(log.kept_rows+log.quarantined_rows).all()
        assert schema['target']=='pickup_count' and schema['timezone']==TZ
        assert len(schema['feature_groups']['F1'])==9
        assert not set(schema['feature_groups']['F1']) & set(schema['forbidden_features'])
        services={}
        for service in ['yellow','green']:
            kept=int(log.loc[log.service_type.eq(service),'kept_rows'].sum())
            quarantined=int(log.loc[log.service_type.eq(service),'quarantined_rows'].sum())
            assert kept==int(audit.loc[audit.service.eq(service),'valid_time_zone_in_month'].sum())
            assert quarantined==sum(pq.ParquetFile(p).metadata.num_rows for p in (clean/'quarantine').glob(f'{service}_*.parquet'))
            hourly=pd.read_parquet(clean/f'{service}_hourly.parquet')
            assert int(hourly.pickup_count.sum())==kept
            ids=policy['services'][service]['selected_zone_ids']
            selected=pd.read_parquet(SHARED/f'03_Chon_khu_vuc/Ket_qua/{service}_selected_hourly.parquet')
            expected=hourly.loc[hourly.zone_id.isin(ids)].sort_values(['zone_id','target_hour']).reset_index(drop=True)
            pd.testing.assert_frame_equal(selected,expected)
            full=pd.read_parquet(fdir/f'{service}_features_all.parquet')
            ready=pd.read_parquet(fdir/f'{service}_features_ready.parquet')
            pd.testing.assert_frame_equal(full,snapshots[(service,'features_all')])
            pd.testing.assert_frame_equal(ready,snapshots[(service,'features_ready')])
            pd.testing.assert_frame_equal(full[selected.columns],selected)
            pd.testing.assert_frame_equal(ready,full.loc[full.sample_usable].reset_index(drop=True))
            # Kiểm tra TOÀN BỘ lag bằng tra timestamp, độc lập với shift theo dòng.
            checked=0
            for zone, group in full.groupby('zone_id',observed=True):
                times=pd.DatetimeIndex(group.target_hour)
                series=group.set_index('target_hour').pickup_count.astype(float)
                for n in [1,2,24,168]:
                    expected_lag=series.reindex(times-pd.Timedelta(hours=n)).to_numpy()
                    np.testing.assert_allclose(group[f'lag_{n}'].to_numpy(),expected_lag,rtol=0,atol=0,equal_nan=True)
                # Dữ liệu thực hiện không thiếu số đếm; dùng tổng tích lũy để đối
                # chiếu rolling độc lập, không dùng lại rolling/shift của code tạo.
                assert series.notna().all()
                cumulative=np.r_[0,series.to_numpy().cumsum()]
                rolling=np.full(len(group),np.nan)
                rolling[24:]=(cumulative[24:len(group)]-cumulative[:len(group)-24])/24
                np.testing.assert_allclose(group.rolling_mean_24.to_numpy(),rolling,rtol=0,atol=1e-10,equal_nan=True)
                assert group.hour.eq(group.target_hour.dt.hour).all()
                assert group.day_of_week.eq(group.target_hour.dt.dayofweek).all()
                assert group.is_weekend.eq(group.target_hour.dt.dayofweek.ge(5).astype(int)).all()
                assert group.history_ready.iloc[:168].eq(False).all() and group.history_ready.iloc[168:].all()
                checked+=len(group)
            excluded=pd.read_parquet(fdir/f'{service}_excluded_samples.parquet')
            assert len(full)==len(ready)+len(excluded)==43430
            assert len(ready)==41750 and len(excluded)==1680
            assert excluded.exclusion_reason.eq('missing_history').all()
            monthly=ready.target_hour.dt.month.value_counts().sort_index().to_dict()
            assert monthly=={1:5760,2:6720,3:7430,4:7200,5:7440,6:7200}
            sample_info=next(x for x in schema['services'] if x['service_type']==service)
            assert sample_info['per_month']=={str(k):v for k,v in monthly.items()}
            assert sample_info['usable_rows']==len(ready)
            # CSV ví dụ có cùng giá trị/số hàng; timestamp trong CSV được đọc lại kèm offset.
            example=pd.read_csv(fdir/f'{service}_example_rows.csv')
            assert len(example)==5 and example.zone_id.tolist()==ready.head(5).zone_id.tolist()
            assert example.pickup_count.tolist()==ready.head(5).pickup_count.tolist()
            services[service]=dict(raw_rows=kept+quarantined,kept_trips=kept,quarantined_trips=quarantined,
                                   all_zone_hourly_rows=len(hourly),selected_zone_ids=ids,
                                   selected_rows=len(selected),ready_rows=len(ready),excluded_rows=len(excluded),
                                   independently_verified_feature_rows=checked,
                                   planned_train_rows=sum(v for k,v in monthly.items() if k<=4),
                                   planned_validation_rows=monthly[5],planned_test_rows=monthly[6])
        after_hashes=source_hashes()
        assert before_hashes==after_hashes
        receipt.update(status='passed',finished_utc=datetime.now(timezone.utc).isoformat(),
                       stage='completed',unit_tests=19 if not skip_tests else 'skipped',
                       source_sha256=after_hashes,raw_unchanged=True,
                       step4_tables_unchanged=True,services=services,
                       limits=['Zero-filled hours assume source completeness; not proof of all real demand.',
                               'No unique trip ID: no claim that all duplicates are identifiable.',
                               'lag_24/168 mean elapsed hours, not always same local clock hour.',
                               'This check covers steps 1-4 only; steps 5-6 are verified by the separate full-foundation audit.'])
        print('PASS: full chain, raw hashes, counts, schemas, selected zones and all 86,860 feature rows.',flush=True)
    except Exception as exc:
        receipt.update(status='failed',error=str(exc),stage='see stage logs')
        raise
    finally:
        report.write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--skip-tests',action='store_true',help='Skip unit tests only; still rerun full real-data chain')
    main(parser.parse_args().skip_tests)

# ĐẦU VÀO: toàn bộ file gốc, code/kết quả hiện tại của bước 1–4 và 19 unit test.
# ĐẦU RA: kết quả bước 1–4 được tạo lại; log và tong_kiem_tra.json trong
# 07_Kiem_tra_va_ban_giao/Ket_qua/Tong_kiem_tra/ ghi bằng chứng hoặc lỗi.
# DÙNG TIẾP: kiểm tra chuỗi đầu vào trước khi thực hiện bước 5; không train mô hình.
