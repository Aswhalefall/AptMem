"""Fetch immutable official source checkouts, or verify existing checkouts. No installs."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent


def verify(name):
    entry = json.loads((ROOT/'sources.lock.json').read_text())[name]
    path = ROOT/'upstream'/name
    commit = subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != entry['commit']:
        raise ValueError(f'{name}: commit mismatch')
    for relative, expected in entry['files'].items():
        if hashlib.sha256((path/relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f'{name}/{relative}: source hash mismatch')
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fetch', action='store_true')
    args = parser.parse_args()
    entries = json.loads((ROOT/'sources.lock.json').read_text())
    for name, entry in entries.items():
        dest = ROOT/'upstream'/name
        if args.fetch and not dest.exists():
            dest.mkdir(parents=True)
            subprocess.run(['git', 'init', str(dest)], check=True)
            subprocess.run(['git', '-C', str(dest), 'remote', 'add', 'origin', entry['url']], check=True)
            subprocess.run(['git', '-C', str(dest), 'fetch', '--depth', '1', 'origin', entry['commit']], check=True)
            subprocess.run(['git', '-C', str(dest), 'checkout', '--detach', 'FETCH_HEAD'], check=True)
        verify(name)
        print(name, entry['commit'], 'verified')

if __name__ == '__main__':
    main()
