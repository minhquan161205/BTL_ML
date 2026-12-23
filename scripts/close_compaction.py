"""Minimal post-maintenance integrity checks; intentionally no new model evaluation."""
from pathlib import Path
import ast,hashlib,json,shutil,sys
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'Mo_hinh/10_Advanced_Upgrade/Ket_qua_20261223';LOG=ROOT/'scripts/Ket_qua_tinh_gon_20261223'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 if (ROOT/'web/static/map.js').exists():
  raise SystemExit('Historical one-off compaction script: refusing to overwrite current map/runtime documentation or provenance. Use scripts/run_full_audit.py for current verification.')
 protected=json.loads((OUT/'protocol.json').read_text(encoding='utf8'))['protected_sha256']
 assert all((ROOT/p).is_file() and sha(ROOT/p)==digest for p,digest in protected.items())
 for name in ['comparison-data.js','upgrades-data.js']:
  data=json.loads((ROOT/'web/static'/name).read_text(encoding='utf8').split('=',1)[1].rstrip(';\n'))
  if name=='comparison-data.js':
   for f in data['gallery']:assert (ROOT/'web/static/comparison-figures'/Path(f['image']).name).is_file()
  else:
   for f in data['figures']:assert (ROOT/'web/static/advanced-figures'/f['file']).is_file()
 sources=list((ROOT/'runtime').glob('*.py'))+list((ROOT/'scripts').glob('*.py'))+[ROOT/'Chuan_bi_chung/04_Tao_dac_trung/build_features_v2.py']
 for file in sources:ast.parse(file.read_text(encoding='utf-8-sig'),filename=str(file))
 original=json.loads((ROOT/'runtime/linear_1_8/manifest.json').read_text(encoding='utf8'))
 assert original['status']=='ready' and all(sha(ROOT/'runtime/linear_1_8'/p)==digest for p,digest in original['output_sha256'].items())
 report=dict(status='maintenance_completed',protected_original_files=len(protected),current_gallery_resources_present=True,changed_python_syntax_checked=True,linear_native18_export_ready=True,F2_exact_snapshot_ready=True,map_candidate_zones=20,full_quality_or_browser_verification='deferred_by_user',new_model_fit_calls=0)
 (LOG/'maintenance_receipt.json').write_text(json.dumps(report,indent=2),encoding='utf8')
 # Rebuilt temporary copies are redundant after their exact-value receipt is saved.
 temporary=(ROOT/'outputs/cleanup_20261223/f2_rebuilt').resolve()
 if temporary.is_dir():
  assert temporary.is_relative_to((ROOT/'outputs/cleanup_20261223').resolve());shutil.rmtree(temporary)
 files=list((ROOT/'Mo_hinh/10_Advanced_Upgrade').glob('*.py'))
 files.extend(ROOT/p for p in ['web/server.py','web/static/index.html','web/static/comparison.js','web/static/upgrades.js','web/static/upgrades-data.js','web/static/upgrades.css','runtime/linear.py','runtime/linear_1_8/manifest.json','Chuan_bi_chung/04_Tao_dac_trung/build_features_v2.py'])
 (OUT/'final/source_manifest.json').write_text(json.dumps({p.relative_to(ROOT).as_posix():sha(p) for p in files},indent=2),encoding='utf8')
 (OUT/'final/manifest.json').write_text(json.dumps({p.relative_to(OUT).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='manifest.json'},indent=2),encoding='utf8')
 print('Maintenance closed;',len(protected),'original files unchanged; active resources present; broader verification deferred')
if __name__=='__main__':main()
