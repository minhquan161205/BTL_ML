"""Explicit scratch/duplicate cleanup; retain data, models, comparisons and runtime deps."""
from pathlib import Path
import json,hashlib,shutil,argparse
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[1]
KEEP_OUTPUTS={'audit_20261223','environment_setup','environment_wheels','modern_model_deps','pretrained','cleanup_20261223','GitHub'}
SCRATCH_OUTPUTS={'chronos3_attempt_20261222','chronos3_inputs','decision_tree_backup_4d6094a3','gitignore_review_20261219','ket_qua_thu_truoc_restore_20261205','linear_completeness_20261223','linear_web_update','model_downloads','review_deep_20261218','review_linear_5ba2aa8','review_system_20261212','review_system_20261220','sao_luu_truoc_doi_web_20261223_115955','scoped_comparison_figures','system_cleanup_20261218','tree_f1_ablation_a9ca80ad','tree_f1_switch_eaec3468','truoc_nang_cap_20261223','truoc_sua_tong_quan_20261223_133106','truoc_tich_hop_so_sanh_20261223_120902'}
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def run(apply=False):
 receipt=ROOT/'outputs/cleanup_20261223';receipt.mkdir(parents=True,exist_ok=True)
 targets=[p for p in (ROOT/'outputs').iterdir() if p.is_dir() and p.name in SCRATCH_OUTPUTS and p.name not in KEEP_OUTPUTS]
 targets.extend(ROOT.glob('*.zip'))
 # Obsolete web figures are copies; source model images and current28 figures remain.
 data=json.loads((ROOT/'web/static/comparison-data.js').read_text(encoding='utf8').split('=',1)[1].rstrip(';\n'))
 retained={Path(g['image']).name for g in data['gallery']}
 retained.update(Path(g['svg']).name for g in data['gallery'] if g.get('svg'))
 targets.extend(p for p in (ROOT/'web/static/comparison-figures').iterdir() if p.is_file() and p.name not in retained)
 # Python bytecode is regenerated; never recurse through the shared Git metadata.
 for folder in ['Chuan_bi_chung','Mo_hinh','scripts','web']:
  targets.extend((ROOT/folder).rglob('__pycache__'))
 targets=[p.resolve() for p in targets]
 for p in targets:
  if not p.is_relative_to(ROOT) or p==ROOT or '.git' in p.parts or p.is_symlink():raise ValueError(f'Unsafe cleanup path: {p}')
 files={f.relative_to(ROOT).as_posix():dict(bytes=f.stat().st_size,sha256=sha(f)) for p in targets for f in (p.rglob('*') if p.is_dir() else [p]) if f.is_file()}
 report=dict(created_utc=datetime.now(timezone.utc).isoformat(),mode='apply' if apply else 'plan',targets=[p.relative_to(ROOT).as_posix() for p in targets],files=files,bytes=sum(f['bytes'] for f in files.values()),policy='Only redundant ZIPs, scratch/backup outputs, unreferenced copied web figures and bytecode. No raw, primary/checkpoint/comparison results or installed runtime dependencies.')
 (receipt/('deletion_receipt.json' if apply else 'plan.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
 if apply:
  report['removed']=[];report['failed']=[]
  for p in targets:
   try:
    if p.is_dir():shutil.rmtree(p)
    else:p.unlink()
    report['removed'].append(p.relative_to(ROOT).as_posix())
   except OSError as error:report['failed'].append(dict(path=p.relative_to(ROOT).as_posix(),error=str(error)))
  report['status']='completed' if not report['failed'] else 'partial'
  (receipt/'deletion_receipt.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
 print(json.dumps(dict(mode=report['mode'],targets=len(targets),files=len(files),MiB=round(report['bytes']/2**20,2)),ensure_ascii=False))

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--apply',action='store_true');run(parser.parse_args().apply)
