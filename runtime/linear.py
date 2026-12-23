"""Load the independently exported native1.8 Linear inference copy."""
from pathlib import Path
import argparse,hashlib,json,sys,warnings
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'Mo_hinh/01_Linear_Regression')]

def load_linear(service):
 import joblib,sklearn
 from sklearn.exceptions import InconsistentVersionWarning
 if service not in ['yellow','green']:raise ValueError('Unknown taxi service')
 base=Path(__file__).parent/'linear_1_8';meta=json.loads((base/'manifest.json').read_text(encoding='utf8'))
 if meta['status']!='ready' or sklearn.__version__!=meta['runtime_sklearn']:raise RuntimeError('Use the verified web/core sklearn1.8 profile')
 for relative,digest in meta.get('source_code_sha256',{}).items():
  with (ROOT/relative).open('rb') as source:actual=hashlib.file_digest(source,'sha256').hexdigest()
  if actual!=digest:raise ValueError('Linear implementation changed; re-export the compatible runtime before inference')
 file=base/f'{service}.joblib'
 with file.open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
 if actual!=meta['output_sha256'][file.name]:raise ValueError('Linear runtime artifact differs from its manifest')
 with warnings.catch_warnings():
  warnings.simplefilter('error',InconsistentVersionWarning);return joblib.load(file)

def main():
 import pandas as pd
 parser=argparse.ArgumentParser();parser.add_argument('--service',required=True,choices=['yellow','green']);parser.add_argument('--input',required=True,type=Path);parser.add_argument('--output',required=True,type=Path);args=parser.parse_args()
 frame=pd.read_parquet(args.input) if args.input.suffix=='.parquet' else pd.read_csv(args.input)
 schema=json.loads((ROOT/'Chuan_bi_chung/05_Chia_tap_va_tien_xu_ly/Ket_qua_v2/feature_schema_v2.json').read_text(encoding='utf8'))
 values=load_linear(args.service).predict(frame[schema['feature_groups']['F2']])
 result=frame[[c for c in ['service_type','target_hour','zone_id'] if c in frame]].copy();result['y_pred']=values;result.to_csv(args.output,index=False)
 print(f'Predicted{len(result)} rows with native sklearn1.8 Linear export; no fitting')

if __name__=='__main__':main()
