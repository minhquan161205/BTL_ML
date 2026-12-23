"""Run repeatable release checks; does not fit models, stage, commit or push.

Use the pinned web/core interpreter. CPU Chronos checks use its base Python or
TAXI_INFERENCE_PYTHON, matching the map worker. Real browser checks are separate.
"""
from pathlib import Path
import datetime,hashlib,json,os,shutil,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'scripts/Ket_qua_kiem_tra_toan_bo_20261223'

def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def browser_result():
 file=ROOT/'web/map_resources/browser_verification.json'
 if not file.exists():return dict(status='NOT_RUN',browser_tested=False)
 data=json.loads(file.read_text(encoding='utf8'))
 stale=[name for name,digest in data.get('source_sha256',{}).items() if not (ROOT/name).is_file() or sha(ROOT/name)!=digest]
 ready=data.get('status')=='PASS' and bool(data.get('source_sha256')) and not stale
 return dict(status='PASS' if ready else 'STALE',browser_tested=ready,source_files_checked=len(data.get('source_sha256',{})),stale_sources=stale,receipt=file.relative_to(ROOT).as_posix())

def main():
 OUT.mkdir(parents=True,exist_ok=True);py=sys.executable;cpu=os.environ.get('TAXI_INFERENCE_PYTHON') or getattr(sys,'_base_executable',py)
 checks=[('environment',[py,'-m','pip','check']),('core',[py,'-B','-X','utf8','scripts/audit_system_core.py']),('archived',[py,'-B','-X','utf8','scripts/audit_archived_experiments.py']),('linear',[py,'-B','-X','utf8','scripts/verify_native_linear.py']),('tree',[py,'-B','-X','utf8','Mo_hinh/03_Decision_Tree/verify_final.py']),('basic_replay',[py,'-B','-X','utf8','scripts/recover_basic_checkpoints.py']),('web_backend',[py,'-B','-X','utf8','-m','unittest','discover','-s','web','-p','test_*.py','-v']),('ensemble_contracts',[py,'-B','-X','utf8','-m','unittest','discover','-s','Mo_hinh/09_RF_Chronos_Validation','-p','test_*.py','-v'])]
 checks.extend((name,['node','web/'+name+'.cjs']) for name in ['test_dashboard','test_comparison','test_upgrades','test_map'])
 checks.extend([('causality',[cpu,'-B','-X','utf8','Mo_hinh/10_Advanced_Upgrade/test_causality.py']),('adapter',[cpu,'-B','-X','utf8','Mo_hinh/10_Advanced_Upgrade/test_forecaster_contract.py']),('advanced_replay',[cpu,'-B','-X','utf8','Mo_hinh/10_Advanced_Upgrade/verify_final.py']),('http',[py,'-B','-X','utf8','web/verify_http_upgrades.py']),('map_fresh_inference',[py,'-B','-X','utf8','web/verify_map_inference.py']),('push',[py,'-B','-X','utf8','scripts/check_push_results.py','--json',str(OUT/'push.json')])])
 records=[]
 for name,command in checks:
  before=time.monotonic()
  with (OUT/(name+'.log')).open('w',encoding='utf8') as log:
   try:code=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=240).returncode
   except subprocess.TimeoutExpired:code=-1
   except OSError as error:log.write(str(error));code=-2
  records.append(dict(name=name,status='PASS' if code==0 else 'FAIL',exit_code=code,seconds=time.monotonic()-before,log=name+'.log'));print(records[-1]['status'],name,flush=True)
 for name in ['core_audit.json','archived_experiments.json','native_linear_replay.json']:
  source=ROOT/'outputs/audit_20261223'/name
  if source.exists():shutil.copy2(source,OUT/name)
 protected=json.loads((ROOT/'Mo_hinh/10_Advanced_Upgrade/Ket_qua_20261223/protocol.json').read_text(encoding='utf8'))['protected_sha256'];changed=[p for p,d in protected.items() if not (ROOT/p).is_file() or sha(ROOT/p)!=d]
 browser=browser_result()
 report=dict(status='PASS_WITH_LIMITATIONS' if all(r['status']=='PASS' for r in records) and not changed else 'FAIL',checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),checks=records,protected_files_unchanged=len(protected) if not changed else None,protected_failures=changed,final_models_refitted=False,basic_equivalent_reproduction='runtime/basic_f1/manifest.json',browser_verification=browser,browser_tested=browser['browser_tested'],limitations=['Retrospective May/June evaluation; no new holdout','Chronos pretraining overlap unresolved','Full official geometry/topology confirmation still pending'])
 if not browser['browser_tested']:
  report['limitations'].append('Actual browser verification absent or stale; recheck UI before final release')
  if report['status']!='FAIL':report['status']='INCOMPLETE_BROWSER'
 (OUT/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8');print(report['status'],flush=True)
 if report['status']=='FAIL':raise SystemExit(1)

if __name__=='__main__':main()
