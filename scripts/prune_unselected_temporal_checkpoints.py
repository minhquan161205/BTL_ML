"""Remove only archived08 weights not selected for any June family comparison."""
from pathlib import Path
import json,hashlib
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 results=[];base=ROOT/'Mo_hinh/08_Temporal_Models'
 for folder in sorted(base.glob('Ket_qua*')):
  table=folder/'test_results.csv'
  if not table.is_file():continue
  test=pd.read_csv(table);keep={f'{r.service}_{r.model}_seed{int(r.seed)}.pt' for r in test.itertuples()}
  deleted=[]
  for file in sorted((folder/'models').glob('*.pt')):
   if file.name in keep:continue
   for target in [file,file.with_name(file.stem+'_training.json')]:
    resolved=target.resolve()
    if not resolved.is_relative_to((folder/'models').resolve()):raise ValueError('Unsafe checkpoint path')
    if target.exists():
     deleted.append(dict(file=target.relative_to(ROOT).as_posix(),bytes=target.stat().st_size,sha256=sha(target)));target.unlink()
  receipt=dict(status='archived_pruned',policy='Retain every checkpoint selected by May for June family comparisons, both services/seeds. Retain all CV/validation/test tables, figures, source and configuration. Unselected weights can be retrained; old verification receipts describe pre-cleanup state.',deleted=deleted,retained_pt_files=sorted(p.name for p in (folder/'models').glob('*.pt')),full_checkpoint_replay_available=False)
  (folder/'cleanup_inventory.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf8');results.append(receipt)
 out=ROOT/'scripts/Ket_qua_tinh_gon_20261223';out.mkdir(exist_ok=True)
 (out/'archived_checkpoint_pruning.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf8')
 print('Pruned',sum(len(r['deleted']) for r in results),'unselected weight/trace files;',round(sum(f['bytes'] for r in results for f in r['deleted'])/2**20,2),'MiB; all comparison tables retained')
if __name__=='__main__':main()
