"""Resolve immutable logical names after the inspection-only layout migration."""
from pathlib import Path

from bench_io import ROOT, dump, load, sha
from inspection5.release_hashes import INDEXES, MIGRATED

# Hashes from both sealed source/original.json files, verified against the originals
# before archiving. Old reports are not part of a new simulator installation.
ARCHIVED_EVIDENCE = {
    "runs/isaac_20261219_hard5/audit.json":
        "7ae7426632336797ddadd51c18bc1d7d8200fe0f315448037bee4fdbd7b055a6",
    "runs/isaac_20261219_hard5/REPORT.md":
        "acee433b5835bd607171cbec1e3f96194dec6f1d143b042e606c8e046928187e",
    "runs/isaac_20261219_hard5/SUMMARY.pdf":
        "b0a39f74603c46e8bdac837a2f25c942858bf440253d691b1db9d6907fc0b7fa",
    "runs/isaac_20261219_hard5/source/SHA256.json":
        "04c12efca437ce3bd71525bd263f886641e00caee9da6cdf3a64931ad4a8879a",
    "runs/isaac_20261219_ko5/audit.json":
        "cfb34de0ba650bb5eb2589e681a11f79f87c91f887be548e73f94f0ef4ccdb18",
    "runs/isaac_20261219_ko5/REPORT.md":
        "10c446a61460dc7ac079fe79a33811e3369e59a235bc5205bd13cfa9b96d6814",
    "runs/isaac_20261219_ko5/SUMMARY.pdf":
        "5c7b3c4f47339780bcff59fc7296101abaad705c3223b63d3d4a27a588306c62",
    "runs/isaac_20261219_ko5/source/SHA256.json":
        "54afb65e9c8cb1cc756dcd62396c0395bdcb7320762a23ad09033ab72aba3fb2",
}


def available_files(root, names):
    """Reject links (including dangling parents), devices and inaccessible paths."""
    found = set()
    for name in names:
        path = root / name
        if path.resolve() != path or path.is_symlink():
            raise ValueError(f"Unexpected link in evidence path: {path}")
        try:
            path.stat()
        except FileNotFoundError:
            continue
        if not path.is_file():
            raise ValueError(f"Not a regular evidence file: {path}")
        found.add(name)
    return found


def _file(root, key):
    root = root.resolve()
    path = root / key
    if (not key or Path(key).is_absolute() or ".." in Path(key).parts or
            path.resolve() != path or not path.is_file()):
        raise ValueError(f"Invalid source file: {key}")
    return path


def evidence():
    root = ROOT / "history"
    names = {k.removeprefix("runs/"): k for k in ARCHIVED_EVIDENCE}
    restored = available_files(root, names)
    if not restored:
        print("[history] 선행 보고 자료는 보관 당시 SHA-256 영수증으로 대조합니다. 원격 원본은 다시 읽지 않습니다.",
              flush=True)
        return ARCHIVED_EVIDENCE.copy()
    if restored != names.keys():
        raise ValueError("Incomplete restoration of prior evidence")
    values = {key: sha(root / name) for name, key in names.items()}
    if values != ARCHIVED_EVIDENCE:
        raise ValueError("Restored prior evidence differs from its archive receipt")
    return values


def source_path(key):
    # The logical key stays the same, even for code that moved under src/.
    shared = key.startswith(("hard5/", "ko5/", "dynamic5/")) or ("/" not in key and key.endswith(".py"))
    return _file(ROOT / "src" if shared else ROOT, key)


def verify_source(index, files, *, write=False):
    """Check both the archived bytes and the current code, including moved sources.

    Only the four exact published indexes can accept registered refactor pairs.
    A new capture always seals the running files and verifier, never the old ones.
    """
    if index.is_symlink():
        raise ValueError(f"Invalid source index: {index}")
    fingerprint = sha(index) if index.is_file() else None
    released = fingerprint in INDEXES
    keys = list(files)
    if released:
        # Keep the historical logical key and archived bytes. Only the current
        # launcher is executable, even if an obsolete root script is still present.
        keys = ["ust.sh" if k == "tools/lab.sh" else k for k in keys]
    else:
        keys.extend(("inspection5/provenance.py", "inspection5/release_hashes.py"))
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate source key")
    paths = {k: source_path("tools/lab.sh" if released and k == "ust.sh" else k) for k in keys}
    live = {k: sha(path) for k, path in paths.items()}
    if write and fingerprint is None:
        for key, path in paths.items():
            dump(index.parent / key, path.read_bytes())
        dump(index, live)
        fingerprint = sha(index)
    saved = load(index)
    if set(saved) != set(live) or sha(index) != fingerprint:
        raise ValueError(f"Changed source index: {index}")
    for key, expected in saved.items():
        if sha(_file(index.parent, key)) != expected:
            raise ValueError(f"Changed archived source: {key}")
        if live[key] != expected and not (released and MIGRATED.get(key) == (expected, live[key])):
            raise ValueError(f"Changed active source: {key}")
    return fingerprint
