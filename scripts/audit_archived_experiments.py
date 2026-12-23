"""Audit historical experiment forecasts without fitting or rewriting their receipts."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/audit_20261223';OUT.mkdir(parents=True,exist_ok=True)

def main():
 gold={}
 for service in ['yellow','green']:
  f=pd.read_parquet(ROOT/f'Chuan_bi_chung/03_Chon_khu_vuc/Ket_qua/{service}_selected_hourly.parquet')
  gold[service]=f.set_index(['target_hour','zone_id']).pickup_count
 rows=[];fail=[]
 for folder in ['05_Chronos_3_Mini','06_Modern_Models','07_Strong_Models','08_Temporal_Models','09_RF_Chronos_Validation']:
  for file in (ROOT/'Mo_hinh'/folder).rglob('*.parquet'):
   f=pd.read_parquet(file)
   if not {'target_hour','zone_id','y_true'}.issubset(f):continue
   pred='y_pred' if 'y_pred' in f else ('ensemble' if 'ensemble' in f else None)
   if pred is None:continue
   service='yellow' if 'yellow' in file.name.lower() else ('green' if 'green' in file.name.lower() else None)
   if service is None:continue
   try:
    keys=pd.MultiIndex.from_frame(f[['target_hour','zone_id']]);assert keys.is_unique
    assert (f.target_hour.dt.year==2023).all() and f.target_hour.dt.month.between(1,6).all()
    np.testing.assert_array_equal(f.y_true,gold[service].loc[keys].to_numpy())
    p=f[pred].to_numpy(float);assert np.isfinite(p).all() and (p>=0).all()
    e=p-f.y_true.to_numpy(float)
    rows.append(dict(file=file.relative_to(ROOT).as_posix(),service=service,n=len(f),MAE=float(np.abs(e).mean()),RMSE=float(np.sqrt((e**2).mean()))))
   except Exception as error:fail.append(dict(file=file.relative_to(ROOT).as_posix(),error=str(error)))
 report=dict(status='PASS' if not fail else 'FAIL',prediction_tables=len(rows),checks='Unique zone-hour keys, canonical labels, January-June scope, finite nonnegative forecasts, recomputed errors',results=rows,failures=fail,checkpoint_replayed=False)
 (OUT/'archived_experiments.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
 print(report['status'],'archived forecast tables',len(rows),'failures',len(fail))
 if fail:raise SystemExit(1)

if __name__=='__main__':main()
