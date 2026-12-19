"""Recheck the saved bilingual inspection experiment without publishing or resuming it."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from inspection5.publications import STEM

LANGUAGES = ("en", "ko")
VERIFIERS = ("auditor_sha256", "shared_checks_sha256", "physical_checks_sha256")


def _compare_audits(saved, fresh):
    """Compare the full serialized evidence. Report changes to verifier code separately."""
    if saved.keys() != fresh.keys():
        raise ValueError(f"Audit fields changed: {sorted(saved.keys() ^ fresh.keys())}")
    changes = {}
    for key in VERIFIERS:
        before, after = saved[key], fresh[key]
        if not all(isinstance(h, str) and re.fullmatch("[0-9a-f]{64}", h) for h in (before, after)):
            raise ValueError(f"Invalid verifier digest: {key}")
        if before != after:
            changes[key] = {"saved": before, "current": after}
    for key in saved.keys() - set(VERIFIERS):
        if (json.dumps(saved[key], sort_keys=True, allow_nan=False)
                != json.dumps(fresh[key], sort_keys=True, allow_nan=False)):
            raise ValueError(f"Recomputed audit differs from saved field: {key}")
    return changes


def _check_language(language):
    from bench_io import load, sha
    from inspection5 import audit, experiment, model_data, policies, rollouts, spec

    base = rollouts.BASE
    if spec.LANGUAGE != language or base.name != f"isaac_20261219_inspection5_{language}":
        raise ValueError("Unexpected experiment language or directory")
    audit_path = base / "audit.json"
    digest = sha(audit_path)
    saved = load(audit_path)
    if load(base / "report_summary.json")["audit_sha256"] != digest:
        raise ValueError("Published report and stored audit do not match")

    # validate_split invokes snapshot. Require a complete, sealed archive first
    # so the collection bootstrap cannot create an absent snapshot.
    source = audit.source_signature(base)
    if source != saved["source_sha256"]:
        raise ValueError("Collection source index changed")
    experiment.validate_split(base, "clean")
    clean = base / "clean"
    for model in spec.MODELS:
        training = policies.receipt(clean, model)
        registered = load(clean / "models" / model / "receipt.json")
        if any(registered[k] != value for k, value in training.items()):
            raise ValueError(f"Changed training receipt: {model}")
    print(f"[{language}] 수집 소스·데이터 분할·학습 기록 {len(spec.MODELS)}개 대조 완료", flush=True)

    data = model_data.dataset(clean / "data")
    if data["manifest_sha256"] != saved["manifest_sha256"]:
        raise ValueError("Changed training inputs")
    del data
    for condition in audit.CONDITIONS:
        panel = model_data.read_panel(base / condition / "eval/inputs.npz")
        if list(zip(panel["tasks"], panel["seeds"], strict=True)) != spec.cases(True):
            raise ValueError(f"Incorrect input schedule: {condition}")
        del panel
    print(f"[{language}] 학습 및 Easy·Hard 입력 확인 완료. 전체 궤적과 영상을 검산합니다.", flush=True)
    fresh = audit.verify(base)
    changes = _compare_audits(saved, fresh)
    if sha(audit_path) != digest:
        raise ValueError("Stored audit changed during verification")
    from inspection5 import provenance, release_hashes
    print(json.dumps(dict(language=language, status="pass", audit_sha256=digest,
                          provenance_sha256=sha(Path(provenance.__file__)),
                          release_hashes_sha256=sha(Path(release_hashes.__file__)),
                          verifier_changes=changes, stats=fresh["stats"]), ensure_ascii=False), flush=True)


# The archive receipt is valid only for this exact ordered pair of audited runs.
ARCHIVED_AUDITS = (
    "b97e92de7e7d0ef8ed732327e13541dfc5730e13c232c24e378d4f541fcc2c25",
    "833d71fe6fcf96d48f509e1eccafc6edd3053f634efbd8d7ed4cb3cd7f0b91b9",
)
ARCHIVED_CSV = "4252e442ad371ea6aebd0524fd636108b7b56791c148494a3b8d8c65a523feca"


def _check_pairs():
    from bench_io import ROOT, load, sha
    from inspection5 import pairs
    from inspection5.provenance import available_files
    from inspection5.publications import PAIRED

    runs = [ROOT / "runs" / f"isaac_20261219_inspection5_{lang}" for lang in LANGUAGES]
    for run in runs:
        if not available_files(run, ("audit.json",)):
            raise ValueError(f"Missing audit: {run}")
    audits = tuple(sha(run / "audit.json") for run in runs)
    report = ROOT / "reports" / f"{STEM}.json"
    name = f"{STEM}_대응시드.csv"
    present = available_files(report.parent, (*PAIRED, report.name, "inspection5_stillness.json"))
    if present:
        if not {report.name, name} <= present:
            raise ValueError("Incomplete restoration of paired report or CSV")
        publication = load(report)
        if audits != tuple(publication["audit_sha256"]):
            raise ValueError("Combined report does not match the two audits")
        files = publication["artifacts"]
        if present - {report.name} != files.keys():
            raise ValueError("Partial or unexpected paired report files")
        if any(sha(report.with_name(k)) != digest for k, digest in files.items()):
            raise ValueError("Published report or CSV changed")
        expected = files[name]
        if audits == ARCHIVED_AUDITS and expected != ARCHIVED_CSV:
            raise ValueError("Published CSV does not match archive receipt")
    else:
        if audits != ARCHIVED_AUDITS:
            raise ValueError("No published CSV or matching archive receipt for these audits")
        expected = ARCHIVED_CSV
        print("[pairs] 한영 대응표를 다시 생성해 보관 당시의 SHA-256 영수증과 대조합니다.", flush=True)
    # Force a scratch location outside the project even if TMPDIR points to a run.
    with TemporaryDirectory(prefix="inspection5-check-", dir="/tmp") as temp:
        output = Path(temp) / name
        count = len(pairs.compare(*runs, output))
        if count != len(pairs.KEYS) or sha(output) != expected:
            raise ValueError("Paired trials or published CSV changed")
    print(json.dumps(dict(status="pass", paired_trials=count, evaluations=2 * count,
                          paired_csv_reference="local" if present else "archive_receipt",
                          paired_csv_sha256=expected)), flush=True)


def _child(language):
    subprocess.run([sys.executable, "-Bu", "-m", "inspection5.verify_saved", "--language", language],
                   env=dict(os.environ, TELEPIX_LANG=language), check=True, stdin=subprocess.DEVNULL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", choices=(*LANGUAGES, "both"), default="both",
                        help="Check one language or check both and reproduce the paired CSV (default).")
    args = parser.parse_args()
    if os.environ.get("TELEPIX_IN_UST") != "1" or not Path("/.dockerenv").exists():
        parser.error("Use bash tools/lab.sh -m inspection5.verify_saved in the existing ust container")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if args.language != "both":
        os.environ["TELEPIX_LANG"] = args.language
        _check_language(args.language)
        return
    # Each language binds its prompt bank at import and uses at most eight audit threads.
    workers = 2 if len(os.sched_getaffinity(0)) >= 16 else 1
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(_child, LANGUAGES))
    _check_pairs()


if __name__ == "__main__":
    main()
