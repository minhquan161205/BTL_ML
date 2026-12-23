"""Reproduction inventory: actual imported package versions and input digests."""
from common import *
import platform,importlib.metadata as metadata

def main():
 paths=[]
 for service in ['yellow','green']:
  paths.extend([ROOT/f'Chuan_bi_chung/02_Lam_sach_du_lieu/Ket_qua/{service}_hourly.parquet',ROOT/f'Chuan_bi_chung/03_Chon_khu_vuc/Ket_qua/{service}_selected_zones.csv',ROOT/f'Chuan_bi_chung/03_Chon_khu_vuc/Ket_qua/{service}_selected_hourly.parquet'])
  for folder,part in [('01_Train','train'),('02_Validation','validation'),('03_Test','test')]:paths.append(ROOT/f'Chuan_bi_chung/05_Chia_tap_va_tien_xu_ly/Ket_qua/{service.title()}/{folder}/{service}_{part}.parquet')
  for fold in [1,2,3]:paths.append(ROOT/f'Mo_hinh/09_RF_Chronos_Validation/Ket_qua_20261222/predictions/{service}_fold{fold}.parquet')
  paths.append(ROOT/f'Mo_hinh/07_Strong_Models/Ket_qua_20261222/models/{service}_TabM_official_seasonal.joblib')
  for name in ['validation_672_joint_zones.parquet','test.parquet']:paths.append(ROOT/f'Mo_hinh/05_Chronos_3_Mini/Ket_qua_thuc_20261222/{service}_{name}')
 paths.extend((ROOT/'outputs/pretrained/chronos-3-mini').glob('*'))
 packages=['numpy','pandas','scipy','scikit-learn','torch','joblib','pyarrow','catboost','tabm','rtdl_num_embeddings','chronos-forecasting','transformers','accelerate','einops','matplotlib','threadpoolctl']
 versions={name:metadata.version(name) for name in packages}
 write(OUT/'environment_and_inputs.json',dict(recorded_utc=datetime.now(timezone.utc).isoformat(),recorded_at='During experiment execution; not a pre-existing blind holdout receipt',python=platform.python_version(),executable=sys.executable,packages=versions,input_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in paths if p.is_file()}))
 (HERE/'requirements_verified.txt').write_text('\n'.join(f'{k}=={v}' for k,v in versions.items())+'\n',encoding='utf8')
 print('Captured',len(paths),'inputs and',len(versions),'package versions')

if __name__=='__main__':main()
