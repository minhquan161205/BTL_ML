"""Replay the native sklearn1.8 Linear export; no refitting or model writes."""
from pathlib import Path
import json,sys
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'Chuan_bi_chung/05_Chia_tap_va_tien_xu_ly')]
from runtime.linear import load_linear
from split_data_v2 import load_split_v2

def main():
 base=ROOT/'Mo_hinh/01_Linear_Regression/Ket_qua_v2';meta=json.loads((base/'Test_thang_6/manifest.json').read_text(encoding='utf8'));checks=[]
 with threadpool_limits(limits=2):
  for service in ['yellow','green']:
   model=load_linear(service)
   for split,folder in [('validation','02_Validation'),('test','03_Test')]:
    X,y,keys=load_split_v2(ROOT/f'Chuan_bi_chung/05_Chia_tap_va_tien_xu_ly/Ket_qua_v2/{service.title()}/{folder}/{service}_{split}.parquet')
    file=base/service.title()/meta['run_id']/'validation_predictions.parquet' if split=='validation' else base/'Test_thang_6'/f'{service}_test.parquet'
    reference=keys[['target_hour','zone_id']].copy();reference['actual']=y.to_numpy();reference=reference.merge(pd.read_parquet(file),on=['target_hour','zone_id'],validate='one_to_one');np.testing.assert_array_equal(reference.actual,reference.y_true)
    prediction=model.predict(X);np.testing.assert_allclose(prediction,reference.y_pred,atol=1e-7,rtol=0)
    checks.append(dict(service=service,split=split,rows=len(y),max_difference=float(abs(prediction-reference.y_pred).max())))
 report=dict(status='PASS',checks=checks,no_fit=True,rows=sum(r['rows'] for r in checks));out=ROOT/'outputs/audit_20261223';out.mkdir(parents=True,exist_ok=True);(out/'native_linear_replay.json').write_text(json.dumps(report,indent=2),encoding='utf8');print('PASS native Linear:',report['rows'],'stored predictions; max difference',max(c['max_difference'] for c in checks))

if __name__=='__main__':main()
