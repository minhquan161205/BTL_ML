"""Run Python arguments in the verified checkpoint profile, without activation."""
from pathlib import Path
import subprocess
import sys

from setup_environments import ROOT, PROFILES, inspect_environment, pins


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in {'linear', 'core'}:
        raise SystemExit('Usage: run_model.cmd linear|core script.py [arguments]')
    profile = 'web' if sys.argv[1] == 'core' else 'linear'
    folder = ROOT/PROFILES[profile]['folder']
    executable = folder/('Scripts/python.exe' if sys.platform == 'win32' else 'bin/python')
    if not executable.is_file() or not (folder/'profile.json').is_file():
        hint = 'Run setup.cmd --profile linear for the original1.7 checkpoints; exported inference uses core runtime/linear.py.' if profile=='linear' else 'Run setup.cmd first.'
        raise SystemExit(f'{profile}: setup is incomplete. {hint}')
    if inspect_environment(executable, pins(profile)) is None:
        raise SystemExit(f'{profile}: versions changed. Run setup.cmd to restore the pinned profile.')
    result = subprocess.run([str(executable), '-B', '-X', 'utf8', *sys.argv[2:]], cwd=ROOT)
    raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
