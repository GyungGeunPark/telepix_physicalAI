"""Build a source-only ZIP for review. Never stages, commits or publishes files."""
import argparse
import hashlib
from pathlib import Path
import re
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = ('.gitignore', '.gitattributes', 'README.md', 'docs/docker.md',
            'compose.yaml', 'compose.gpu.yaml', 'docker/runtime.Dockerfile',
            'src/*.py', 'src/*/*.py', 'src/dynamic5/print.css', 'src/dynamic5/print.mjs',
            'bench_gr/*.py', 'inspection5/*.py', 'lab_core/*.py', 'lab_core/preview_config.json',
            'lab_eval/*.py', 'static/*.html', 'static/*.css', 'static/*.js',
            'tools/*.py', 'tools/*.sh', 'tests/*.py', 'tests/*.mjs')
SENSITIVE = re.compile(rb'-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----|https?://[^/\s]+:[^/\s]+@|'
                       rb'\b(?:gh[pousr]_[a-zA-Z0-9]{30,}|sk-[a-zA-Z0-9_-]{30,})')


def files():
    for pattern in PATTERNS:
        entries = sorted(ROOT.glob(pattern))
        if not entries:
            raise FileNotFoundError(pattern)
        for p in entries:
            if not p.is_file() or p.resolve() != p or p.stat().st_size > 2_000_000:
                raise ValueError(f'Unexpected entry {p}')
            data = p.read_bytes()
            data.decode('utf-8')
            if SENSITIVE.search(data) or b'\x00' in data:
                raise ValueError(f'Review file before release: {p}')
            yield p.relative_to(ROOT).as_posix(), data


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, help='new ZIP path; omit to list only')
    args = cli.parse_args()
    items = dict(files())
    if not args.output:
        print(*sorted(items), sep='\n')
        return
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(args.output, 'x', zipfile.ZIP_DEFLATED) as package:
        for name, data in sorted(items.items()):
            package.writestr('telepix/' + name, data)
    with zipfile.ZipFile(args.output) as package:
        if len(items) != len(package.namelist()) or any(
                package.read('telepix/' + k) != v for k, v in items.items()):
            raise ValueError('ZIP verification failed')
    print(len(items), 'files', hashlib.sha256(args.output.read_bytes()).hexdigest(), args.output)


if __name__ == '__main__':
    main()
