"""Inventory or stream the private, fixed-path GPU runtime from the original ust.

No repository root, home directory, Docker writable layer, credentials, training
runs or pretrained weights are exported wholesale. Review the inventory before
using --tar. The resulting runtime is private, never a GitHub upload.
"""
import argparse
import os
from pathlib import Path
import stat
import subprocess
import sys

WS = Path('/workspace/isaaclab/ust_ws')
PROJECT = WS / 'telepix'
WALKER = WS / '3humanoid/UBTech_walker_S2'
LOCAL = Path('/root/.local')
EXCLUDED = {'.git', '.hg', '.svn', '__pycache__', '.ssh', '.gnupg', '.aws',
            '.cache', '.netrc', '.pypirc', '.npmrc', '.env', 'auth.json',
            '.codex', '.claude', 'credentials.json', 'token', 'tokens.json'}


def required():
    python = LOCAL / 'share/uv/python/cpython-3.12-linux-x86_64-gnu'
    version = python.resolve(strict=True)
    if version.parent != python.parent or not version.name.startswith('cpython-3.12.'):
        raise ValueError('Unexpected uv interpreter location')
    yield LOCAL / 'bin/uv'
    yield version
    if python != version:
        yield python
    for key in ('.venvs/lerobot', '.venvs/isaaclab3', '.runtime/isaaclab3/native/bin/ffmpeg',
                '.runtime/isaaclab3/native/os-root', '.runtime/isaaclab3/native/browser',
                '.runtime/isaaclab3/native/node'):
        yield WS / key
    for key in ('simulation/python.sh', 'runtime/groot17_python.sh',
                'runtime/groot17/venv', 'runtime/groot17/video_cpu', 'runtime/groot17/ffmpeg7',
                'runtime/release_20261117/python_packages', 'runtime/python_packages',
                'GlobalHumanoidRobotChallenge_2026_Baseline/src/lerobot',
                'GlobalHumanoidRobotChallenge_2026_Baseline/LICENSE',
                'external/isaac_groot_n17/gr00t', 'external/isaac_groot_n17/LICENSE',
                'correction_lab/static/fonts/NotoSansKR-wght.ttf',
                'correction_lab/static/fonts/NotoSansKR-OFL.txt'):
        yield WALKER / key
    yield PROJECT / '.venv/lib/python3.12/site-packages'
    yield PROJECT / 'assets'
    for task in ('fit', 'inspect'):
        for ext in ('json', 'usdc'):
            yield PROJECT / f'runs/isaac_probe/assets/{task}.{ext}'


def walk(root):
    if root.name in EXCLUDED or root.name.startswith('.env.') or root.suffix.lower() in (
            '.pyc', '.pyo', '.log', '.key', '.p12', '.pfx', '.safetensors', '.ckpt'):
        return
    mode = root.lstat().st_mode
    if stat.S_ISLNK(mode):
        # Never dereference links, including absolute links to Isaac Sim or uv.
        yield root
    elif stat.S_ISREG(mode):
        yield root
    elif stat.S_ISDIR(mode):
        yield root
        for child in sorted(root.iterdir()):
            yield from walk(child)
    else:
        raise ValueError(f'Unexpected filesystem object {root}')


def inventory():
    for root in required():
        if root.parent.resolve(strict=True) != root.parent:
            raise ValueError(f'Untrusted parent {root}')
        count = total = 0
        for f in walk(root):
            count += 1
            total += f.lstat().st_size
            yield str(f.relative_to('/'))
        if not count:
            raise RuntimeError(f'Empty dependency {root}')
        print(f'{count:7d}  {total:14d}  {root}', file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tar', action='store_true', help='send an uncompressed private tar to stdout')
    args = parser.parse_args()
    if not Path('/.dockerenv').is_file() or Path(__file__).resolve().parent.parent != PROJECT:
        parser.error('Run inside the original ust at the mounted project path')
    if args.tar and sys.stdout.isatty():
        parser.error('Redirect stdout to a file outside the repository')
    entries = list(inventory())
    if len(entries) != len(set(entries)):
        raise RuntimeError('Overlapping inputs')
    names = set(entries)
    for item in entries:
        path = Path('/') / item
        if path.is_symlink():
            target = path.resolve(strict=True)
            if (str(target.relative_to('/')) not in names
                    and not target.is_relative_to('/isaac-sim/kit/python/bin')):
                raise ValueError(f'Link outside the runtime: {item}')
    if args.tar:
        payload = b''.join(os.fsencode(p) + b'\0' for p in entries)
        subprocess.run(['tar', '--format=posix', '--no-recursion', '--null', '-cf', '-', '-T', '-'],
                       input=payload, cwd='/', check=True)
    else:
        print(*entries, sep='\n')


if __name__ == '__main__':
    main()
