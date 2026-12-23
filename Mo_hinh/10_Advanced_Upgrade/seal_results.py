"""Clarify cached timings and seal final provenance after functional verification."""
from common import *
import subprocess

def main():
 file=OUT/'multihorizon/foundation_metrics.csv';frame=pd.read_csv(file)
 if 'predict_seconds' in frame:
  frame=frame.rename(columns={'predict_seconds':'observed_execution_seconds'})
  frame['timing_scope']='Completed-cache replay plus direct RF prediction; excludes earlier Chronos cache generation. Not a fresh-inference latency benchmark.'
  frame.to_csv(file,index=False)
 subprocess.run([sys.executable,'-B','-X','utf8',str(HERE/'finalize.py')],cwd=ROOT,check=True)
 subprocess.run(['node',str(ROOT/'web/test_upgrades.cjs')],cwd=ROOT,check=True)
 # Source fingerprints include exactly the implemented code and result display assets.
 sources=list(HERE.glob('*.py'))+[HERE/'README.md',HERE/'requirements_verified.txt']
 sources.extend([ROOT/'web/server.py',ROOT/'web/static/index.html',ROOT/'web/static/comparison.js',ROOT/'web/static/upgrades.js',ROOT/'web/static/upgrades.css',ROOT/'web/static/upgrades-data.js'])
 write(OUT/'final/source_manifest.json',{p.relative_to(ROOT).as_posix():sha(p) for p in sources})
 write(OUT/'final/manifest.json',{p.relative_to(OUT).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='manifest.json'})
 verify=json.loads((OUT/'final/verification.json').read_text(encoding='utf8'));assert verify['status']=='PASS'
 print('FINAL PROVENANCE SEALED; cached timing scope explicit; existing inference verification retained',flush=True)

if __name__=='__main__':main()
