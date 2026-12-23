"""Create fixed, isolated checkpoint runtimes without changing global Python.

Normal: python scripts/setup_environments.py
This machine's offline bootstrap: python scripts/setup_environments.py --profile web --copy-installed
The optional bootstrap copies only distributions whose exact pinned versions are
already installed in the same base Python; it never links to global site-packages.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import importlib.metadata as metadata
import json
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PROFILES = {'web': {'python': (3, 14), 'folder': '.venv-web'},
            'linear': {'python': (3, 13), 'folder': '.venv-linear'}}


def pins(profile):
    result = {}
    for line in (ROOT/'scripts/environments'/f'{profile}.txt').read_text(encoding='utf8').splitlines():
        line = line.split('#', 1)[0].strip()
        if line:
            key, value = line.split('==')
            result[key] = value
    return result


def python_for(version):
    if sys.version_info[:2] == version:
        return [sys.executable]
    if os.name == 'nt':
        candidate = ['py', f'-{version[0]}.{version[1]}']
    else:
        binary = shutil.which(f'python{version[0]}.{version[1]}')
        if not binary:
            raise RuntimeError(f'Install Python {version[0]}.{version[1]} first.')
        candidate = [binary]
    r = subprocess.run(candidate + ['-c', 'import sys; print(sys.executable)'], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f'Install Python {version[0]}.{version[1]} first.')
    return [r.stdout.strip()]


def inspect_environment(executable, expected):
    code = "import sys,importlib.metadata as m,json; names=json.loads(sys.argv[1]); print(json.dumps({'python':list(sys.version_info[:3]),'packages':{n:m.version(n) for n in names}}))"
    r = subprocess.run([str(executable), '-B', '-c', code, json.dumps(list(expected))], capture_output=True, text=True)
    if r.returncode:
        return None
    result = json.loads(r.stdout)
    return result if result['packages'] == expected else None


def copy_installed(profile, destination, expected):
    if sys.version_info[:2] != PROFILES[profile]['python']:
        raise RuntimeError('Offline copy must run under the exact base Python of this profile.')
    for name, wanted in expected.items():
        if metadata.version(name) != wanted:
            raise RuntimeError(f'Installed {name} does not match {wanted}; use normal installation.')
    target = destination/'Lib/site-packages' if os.name == 'nt' else destination/f'lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages'
    target.mkdir(parents=True, exist_ok=True)
    copied = 0
    for name in expected:
        distribution = metadata.distribution(name)
        source_root = Path(distribution.locate_file('')).resolve()
        for item in distribution.files or []:
            if '__pycache__' in item.parts or str(item).endswith(('.pyc', '.pyo')):
                continue
            relative = Path(str(item))
            source = Path(distribution.locate_file(item)).resolve()
            # Never copy arbitrary files outside this distribution's site-packages.
            if not source.is_relative_to(source_root) or '..' in relative.parts or not source.is_file():
                continue
            dest = (target/relative).resolve()
            if not dest.is_relative_to(target.resolve()):
                raise RuntimeError('Unsafe distribution path')
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.is_file() or dest.stat().st_size != source.stat().st_size or dest.stat().st_mtime_ns != source.stat().st_mtime_ns:
                shutil.copy2(source, dest)
            copied += 1
    return copied


def setup(profile, offline_copy=False):
    specification = PROFILES[profile]
    destination = ROOT/specification['folder']
    executable = destination/('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    expected = pins(profile)
    if not executable.is_file():
        subprocess.run(python_for(specification['python']) + ['-m', 'venv', str(destination)], check=True)
    version = subprocess.check_output([str(executable), '-c', 'import sys;print(str(sys.version_info.major)+"."+str(sys.version_info.minor))'], text=True).strip()
    if version != '.'.join(map(str, specification['python'])):
        raise RuntimeError(f'{destination.name} has the wrong Python; preserve/rename it and run setup again.')
    receipt = inspect_environment(executable, expected)
    method = 'existing_verified'
    if receipt is None:
        if offline_copy:
            print(f'{profile}: copying exact installed packages into isolated environment...', flush=True)
            count = copy_installed(profile, destination, expected)
            method = f'copied {count} installed files; no global site-packages'
        else:
            print(f'{profile}: installing pinned requirements...', flush=True)
            wheels = ROOT/'outputs/environment_wheels'
            command = [str(executable), '-X', 'utf8', '-m', 'pip', 'install', '--only-binary=:all:', '--retries', '0', '--timeout', '15',
                       '--requirement', str(ROOT/'scripts/environments'/f'{profile}.txt')]
            if wheels.is_dir():
                command += ['--find-links', str(wheels)]
            subprocess.run(command, check=True)
            method = 'pip_pinned_requirements'
        receipt = inspect_environment(executable, expected)
    if receipt is None:
        raise RuntimeError('Installed versions do not match the profile.')
    subprocess.run([str(executable), '-X', 'utf8', '-m', 'pip', 'check'], check=True)
    if profile == 'linear':
        subprocess.run([str(executable), '-B', '-X', 'utf8', str(ROOT/'scripts/verify_linear_runtime.py')], cwd=ROOT, check=True)
    receipt.update(profile=profile, method=method, system_site_packages=False,
                   checked_at=datetime.now(timezone.utc).isoformat())
    (destination/'profile.json').write_text(json.dumps(receipt, indent=2), encoding='utf8')
    print(f'PASS {profile}: {executable}', flush=True)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', choices=['all', *PROFILES], default='web',
                        help='Default web/core1.8 includes exported Linear inference; linear/all adds optional original1.7 runtime.')
    parser.add_argument('--copy-installed', action='store_true')
    args = parser.parse_args()
    selected = list(PROFILES) if args.profile == 'all' else [args.profile]
    output = ROOT/'outputs/environment_setup'
    output.mkdir(parents=True, exist_ok=True)
    report = {}
    for profile in selected:
        try:
            report[profile] = {'status': 'PASS', 'environment': setup(profile, args.copy_installed)}
        except Exception as exc:
            report[profile] = {'status': 'INCOMPLETE', 'error': str(exc)}
            print(f'INCOMPLETE {profile}: {exc}', file=sys.stderr, flush=True)
    (output/f'setup_{args.profile}.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    if any(row['status'] != 'PASS' for row in report.values()):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
