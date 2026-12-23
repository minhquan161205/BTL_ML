"""Recover exact weather inputs from committed F2 tables, not fabricate missing CSVs."""
from pathlib import Path
import hashlib,json
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1]
WEATHER=['temperature_2m','relative_humidity_2m','precipitation','snowfall','wind_speed_10m','cloud_cover']
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 base=ROOT/'Chuan_bi_chung/04_Tao_dac_trung';out=base/'Nguon_F2';out.mkdir(exist_ok=True);blocks=[];sources={}
 for service in ['yellow','green']:
  source=base/f'Ket_qua_v2/{service}_features_all_v2.parquet';sources[source.relative_to(ROOT).as_posix()]=sha(source)
  f=pd.read_parquet(source,columns=['zone_id','target_hour',*WEATHER]);f['target_hour_utc']=f.pop('target_hour').dt.tz_convert('UTC');blocks.append(f)
 frame=pd.concat(blocks,ignore_index=True)
 for col in WEATHER:assert frame.groupby(['zone_id','target_hour_utc'])[col].nunique().max()==1
 frame=frame.drop_duplicates(['zone_id','target_hour_utc']).sort_values(['zone_id','target_hour_utc']).reset_index(drop=True)
 assert frame.notna().all().all() and np.isfinite(frame[WEATHER].to_numpy()).all()
 assert frame.groupby('zone_id').size().eq(4343).all()
 file=out/'weather_snapshot.parquet';frame.to_parquet(file,index=False,compression='zstd')
 schema=json.loads((base/'Ket_qua_v2/feature_schema_v2.json').read_text(encoding='utf8'))
 meta=dict(status='ready',kind='derived_exact_feature_snapshot',sha256=sha(file),source_sha256=sources,rows=len(frame),zones=sorted(map(int,frame.zone_id.unique())),original_external_sources=schema['external_sources'],coordinates_required=False,information_availability='Historical same-hour weather from stored F2. This does not establish issue_time or observed-at-origin availability. Not a recovered original weather CSV.')
 (out/'manifest.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf8')
 print('Recovered exact weather snapshot',len(frame),'rows;',frame.zone_id.nunique(),'zones; original CSV provenance retained as missing')
if __name__=='__main__':main()
