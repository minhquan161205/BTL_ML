"""Collect independent fits, verify real inference, then publish local result assets."""
from common import *
import subprocess,time

def run(args):
 print('FINAL CHECK',args[-1],flush=True);subprocess.run(args,cwd=ROOT,check=True)

def main():
 while not all((OUT/f'multihorizon/status_{name}.json').exists() for name in ['TCN_fixed_graph','TCN_adaptive_graph']):time.sleep(5)
 run([sys.executable,'-B','-X','utf8',str(HERE/'run_multihorizon.py'),'--collect'])
 while not (OUT/'multihorizon/foundation_status.json').exists():time.sleep(5)
 for script in ['interval_subgroups.py','finalize.py','verify_final.py','integrate_web.py']:run([sys.executable,'-B','-X','utf8',str(HERE/script)])
 for script in ['test_comparison.cjs','test_upgrades.cjs']:run(['node',str(ROOT/'web'/script)])
 run([str(ROOT/'.venv-web/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'web/verify_http_upgrades.py')])
 source=list(HERE.glob('*.py'))+[HERE/'README.md',HERE/'requirements_verified.txt']
 source.extend([ROOT/'web/server.py',ROOT/'web/static/index.html',ROOT/'web/static/comparison.js',ROOT/'web/static/upgrades.js',ROOT/'web/static/upgrades.css',ROOT/'web/static/upgrades-data.js'])
 write(OUT/'final/source_manifest.json',{p.relative_to(ROOT).as_posix():sha(p) for p in source})
 write(OUT/'final/manifest.json',{p.relative_to(OUT).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='manifest.json'})
 print('EXPERIMENT AND LOCAL WEB COMPLETE',flush=True)

if __name__=='__main__':main()
