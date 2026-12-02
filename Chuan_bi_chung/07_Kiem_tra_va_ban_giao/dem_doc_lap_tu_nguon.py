"""ĐẾM LẠI TRỰC TIẾP 12 NGUỒN BẰNG MA TRẬN NUMPY, KHÔNG DÙNG GROUPBY BƯỚC 2.

Đối chiếu mọi ô của lưới 263 vùng × 4.343 giờ mỗi dịch vụ để kiểm tra độc lập
phép gom chuyến, thời gian và tổng lượt. Không ghi lại hoặc thay đổi dữ liệu nguồn.
"""
from pathlib import Path
import json
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def main():
    shared=Path(__file__).resolve().parents[1]; root=shared.parent
    tz='America/New_York'
    start=pd.Timestamp('2023-01-01',tz=tz)
    end=pd.Timestamp('2023-07-01',tz=tz)
    hours=pd.date_range(start,end,inclusive='left',freq='h')
    hour_ns=pd.Timedelta(hours=1).value
    origin=start.tz_convert('UTC').value
    results={}
    for service in ['yellow','green']:
        matrix=np.zeros((263,len(hours)),dtype=np.int64)
        global_hours=np.zeros(len(hours),dtype=np.int64)
        raw_rows=0; kept_rows=0; per_file=[]
        pickup=('tpep' if service=='yellow' else 'lpep')+'_pickup_datetime'
        for month in range(1,7):
            path=root/f'data_{service}/{service}_tripdata_2023-{month:02}.parquet'
            lower=pd.Timestamp(2023,month,1); upper=lower+pd.offsets.MonthBegin(1)
            kept_file=0; source_file_rows=0
            for batch in pq.ParquetFile(path).iter_batches(batch_size=100_000,columns=[pickup,'PULocationID']):
                data=batch.to_pandas()
                t=pd.to_datetime(data[pickup],errors='coerce')
                z=pd.to_numeric(data.PULocationID,errors='coerce')
                inside=t.ge(lower)&t.lt(upper)
                local=t.where(inside).dt.tz_localize(tz,nonexistent='NaT',ambiguous='NaT')
                # Giờ nguồn có quan sát: kiểm tra giả định điền 0 của lần chạy thật.
                seen=local.notna()
                ns=local[seen].dt.tz_convert('UTC').dt.as_unit('ns').astype('int64').to_numpy()
                offsets=((ns-origin)//hour_ns).astype(np.int64)
                np.add.at(global_hours,offsets,1)
                valid=seen & z.ge(1) & z.le(263) & z.eq(z.round())
                ns=local[valid].dt.tz_convert('UTC').dt.as_unit('ns').astype('int64').to_numpy()
                offsets=((ns-origin)//hour_ns).astype(np.int64)
                zone_indices=z[valid].to_numpy(dtype=np.int64)-1
                # Mỗi chuyến cộng đúng 1 vào một ô, không cộng số khách/tiền cước.
                np.add.at(matrix,(zone_indices,offsets),1)
                source_file_rows+=len(data); kept_file+=int(valid.sum())
            raw_rows+=source_file_rows; kept_rows+=kept_file
            per_file.append(dict(file=path.name,raw_rows=source_file_rows,kept_rows=kept_file))
            print(f'Independent count: {path.name}',flush=True)
        actual=pd.read_parquet(shared/f'02_Lam_sach_du_lieu/Ket_qua/{service}_hourly.parquet')
        actual=actual.sort_values(['zone_id','target_hour']).reset_index(drop=True)
        expected_index=pd.MultiIndex.from_product([range(1,264),hours],names=['zone_id','target_hour'])
        pd.testing.assert_index_equal(pd.MultiIndex.from_frame(actual[['zone_id','target_hour']]),expected_index,exact=False)
        # Không chỉ so tổng: mọi vùng/giờ phải bằng nhau.
        assert actual.pickup_count.notna().all()
        np.testing.assert_array_equal(actual.pickup_count.to_numpy(dtype=np.int64),matrix.reshape(-1))
        assert (global_hours>0).all() and int(matrix.sum())==kept_rows
        expected_flags=np.where(matrix.reshape(-1)>0,'observed_pickups','assumed_zero_source_complete')
        np.testing.assert_array_equal(actual.quality_flag.astype(str).to_numpy(),expected_flags)
        log=pd.read_csv(shared/'02_Lam_sach_du_lieu/Ket_qua/cleaning_log.csv')
        for record in per_file:
            saved=log.loc[log.source_file.eq(record['file'])].iloc[0]
            assert saved.raw_rows==record['raw_rows'] and saved.kept_rows==record['kept_rows']
        results[service]=dict(raw_rows=raw_rows,kept_rows=kept_rows,quarantined_rows=raw_rows-kept_rows,
                              verified_hourly_cells=matrix.size,source_hours_observed=int((global_hours>0).sum()),
                              per_file=per_file)
    target=Path(__file__).resolve().parent/'Ket_qua/dem_doc_lap_tu_nguon.json'
    target.write_text(json.dumps(dict(status='passed',created_utc=datetime.now(timezone.utc).isoformat(),
                                     method='numpy.add.at on raw trips, no groupby reuse',services=results),
                                 ensure_ascii=False,indent=2),encoding='utf-8')
    print('PASS: every hourly cell matches independent raw-source counting for both services.')


if __name__=='__main__':
    main()

# ĐẦU VÀO: 12 Parquet gốc và hai bảng hourly/cleaning_log bước 2.
# ĐẦU RA: Ket_qua/dem_doc_lap_tu_nguon.json; không sửa file nguồn hoặc bảng giờ.
# DÙNG TIẾP: chứng cứ kiểm tra phép tổng hợp trước khi bàn giao nền tảng huấn luyện.
