"""Check result visibility before git add/commit/push; does not stage or push.

Run from the repository root: python -B scripts/check_push_results.py
Exit 1 means a result is unexpectedly ignored or a file exceeds 100 MiB.
This checks the current machine's effective Git exclusions as well as the
repository rules. It cannot verify remote permissions or network availability.
"""
from pathlib import Path
import argparse
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
IGNORED_DIRS = {'__pycache__', '.venv', 'venv', '.ipynb_checkpoints', '.vscode', '.idea', '.git'}
RESULT_EXTENSIONS = {'.py','.ipynb','.md','.txt','.csv','.json','.geojson','.topojson','.parquet','.png','.svg','.cjs',
    '.html','.css','.js','.pdf','.docx','.pptx','.sha256','.log','.joblib','.pkl',
    '.npy','.npz','.onnx','.h5','.hdf5','.keras','.pt','.pth','.bin'}


def git(*args, data=None):
    r = subprocess.run(['git', *args], cwd=ROOT, input=data, capture_output=True)
    if r.returncode not in [0,1]:
        raise RuntimeError(r.stderr.decode('utf8',errors='replace'))
    return r


def intentional(path):
    p=Path(path)
    return (any(part in IGNORED_DIRS or part.startswith('Thu_chay') for part in p.parts)
        or 'Thu_nghiem_mot_cay' in p.parts or 'quarantine' in p.parts
        or p.name=='.env' or p.name.startswith('.env.') or p.suffix in {'.zip','.tmp'})


def check():
    candidates=[]
    for name in ['Mo_hinh','Chuan_bi_chung','scripts','web','runtime']:
        for p in (ROOT/name).rglob('*'):
            rel=p.relative_to(ROOT).as_posix()
            if p.is_file() and not intentional(rel) and p.suffix.lower() in RESULT_EXTENSIONS:
                candidates.append(rel)
    payload=b'\0'.join(p.encode('utf8') for p in candidates)+b'\0' if candidates else b''
    ignored=[]
    if candidates:
        ignored=[p.decode('utf8') for p in git('check-ignore','--no-index','-z','--stdin',data=payload).stdout.split(b'\0') if p]
    details=[]
    for p in ignored:
        rule=git('check-ignore','--no-index','-v',p).stdout.decode('utf8',errors='replace').strip()
        details.append(dict(path=p,rule=rule))
    eligible=[p.decode('utf8') for p in git('ls-files','--cached','--others','--exclude-standard','-z').stdout.split(b'\0') if p]
    large=[];tracked_excluded=[]
    for name in eligible:
        path=ROOT/name
        if not path.is_file():continue
        size=path.stat().st_size
        if size>50*1024**2:
            large.append(dict(path=name,MiB=round(size/1024**2,2),blocked_over_100_MiB=size>100*1024**2))
    # A tracked file is not removed from Git merely by adding an ignore rule.
    for name in [p.decode('utf8') for p in git('ls-files','--cached','-z').stdout.split(b'\0') if p]:
        if intentional(name) or Path(name).parts[0] in ['data_yellow','data_green','outputs']:
            tracked_excluded.append(name)
    errors=bool(details or tracked_excluded or any(p['blocked_over_100_MiB'] for p in large))
    return dict(status='FAIL' if errors else 'PASS',result_candidates_checked=len(candidates),
        git_eligible_files=len(eligible),unexpectedly_ignored=details,
        tracked_raw_cache_backup_paths=tracked_excluded,large_files=large,
        note='Only current files under the repository project directories are checked. Put final results there; outputs/ and raw directories stay excluded. No files were staged or pushed.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json',type=Path,help='Optional report destination')
    args=parser.parse_args()
    result=check()
    if args.json:
        args.json.parent.mkdir(parents=True,exist_ok=True)
        args.json.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(f'{result["status"]}: checked {result["result_candidates_checked"]} result/source files; '
          f'{len(result["unexpectedly_ignored"])} unexpectedly ignored; '
          f'{len(result["tracked_raw_cache_backup_paths"])} tracked raw/cache/backup paths.')
    for row in result['unexpectedly_ignored']:print('IGNORED:',row['rule'])
    for row in result['large_files']:print('SIZE:',row)
    for name in result['tracked_raw_cache_backup_paths']:print('TRACKED EXCLUDED:',name)
    if result['status']=='FAIL':sys.exit(1)


if __name__=='__main__':main()
