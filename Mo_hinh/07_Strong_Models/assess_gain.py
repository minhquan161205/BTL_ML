"""Exploratory paired 7-day block bootstrap on June; never used for selection."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from verify_and_summarize import ROOT,OLD,STRONG,CHRONOS,BLEND,OUT,read


def selected_table(service,selected):
    if selected=='Random Forest V2':
        return ROOT/f'Mo_hinh/04_Random_Forest/rf_v2/Ket_qua/Test_thang_6/{service}_test.parquet'
    if selected.startswith('Chronos3Mini_'):return CHRONOS/f'{service}_test.parquet'
    if selected.startswith('RF_plus_'):return BLEND/'predictions'/f'{service}_test.parquet'
    for folder in [STRONG,OLD]:
        p=folder/'predictions'/f'{service}_{selected}_test.parquet'
        if p.exists():return p
    raise FileNotFoundError(f'No June predictions for the May-selected candidate {selected}')


def main():
    selected=read(OUT/'selection.json')['selected_by_May']
    rng=np.random.default_rng(42)
    n,block,reps=30,7,2000
    starts=rng.integers(0,n,size=(reps,5))
    indices=((starts[:,:,None]+np.arange(block))%n).reshape(reps,-1)[:,:n]
    rows=[]
    for service in ['yellow','green']:
        tab=pd.read_parquet(selected_table(service,selected)).sort_values(['target_hour','zone_id']).reset_index(drop=True)
        ref=pd.read_parquet(ROOT/f'Mo_hinh/04_Random_Forest/rf_v2/Ket_qua/Test_thang_6/{service}_test.parquet').sort_values(['target_hour','zone_id']).reset_index(drop=True)
        pd.testing.assert_frame_equal(tab[['target_hour','zone_id']],ref[['target_hour','zone_id']],check_dtype=False)
        np.testing.assert_array_equal(tab.y_true,ref.y_true)
        frame=pd.DataFrame(dict(day=tab.target_hour.dt.tz_convert('America/New_York').dt.date,
                               candidate_error=(tab.y_pred-tab.y_true).abs(),
                               reference_error=(ref.y_pred-ref.y_true).abs()))
        counts=frame.groupby('day').size()
        assert len(counts)==30 and counts.eq(240).all()
        daily=frame.groupby('day')[['candidate_error','reference_error']].mean()
        cand=daily.candidate_error.to_numpy();forest=daily.reference_error.to_numpy()
        gain=100*(1-cand[indices].mean(axis=1)/forest[indices].mean(axis=1))
        lo,hi=np.quantile(gain,[.025,.975])
        rows.append(dict(service=service,candidate=selected,reference='Random Forest V2',
            candidate_MAE=float(cand.mean()),reference_MAE=float(forest.mean()),
            MAE_reduction_pct=float(100*(1-cand.mean()/forest.mean())),
            exploratory_95pct_low=float(lo),exploratory_95pct_high=float(hi),
            interval_excludes_zero=bool(lo>0 or hi<0),days=30,block_days=7,resamples=reps,
            interpretation='Positive reduction is better. Exploratory percentile bootstrap on a repeatedly examined month; not proof of future generalization.'))
    pd.DataFrame(rows).to_csv(OUT/'paired_block_bootstrap.csv',index=False)
    with (OUT/'BAO_CAO_TONG_HOP.md').open('a',encoding='utf-8') as f:
        f.write('\n## Độ bất định của chênh lệch với RF V2\n\n')
        f.write('Bootstrap ghép cặp theo block 7 ngày, 2.000 lần lấy mẫu từ 30 ngày June, cùng block cho hai dịch vụ. Đây là phân tích thăm dò trên tháng đã được xem nhiều lần, không thay thế holdout mới.\n\n')
        f.write('| Dữ liệu | Giảm MAE (%) | Khoảng bootstrap 95% (%) |\n|---|---:|---:|\n')
        for row in rows:f.write(f'| {row["service"]} | {row["MAE_reduction_pct"]:.3f} | [{row["exploratory_95pct_low"]:.3f}; {row["exploratory_95pct_high"]:.3f}] |\n')
        f.write('\nKhông dùng bootstrap hoặc điểm June để chọn lại trọng số/cấu hình.\n')
    print(pd.DataFrame(rows)[['service','candidate_MAE','reference_MAE','MAE_reduction_pct','exploratory_95pct_low','exploratory_95pct_high']].to_string(index=False))


if __name__=='__main__':main()
