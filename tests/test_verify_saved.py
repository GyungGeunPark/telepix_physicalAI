"""The bilingual recheck must not publish, resume or silently change evidence."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import bench_io
from inspection5 import pairs, rollouts, spec, verify_saved


class SavedVerification(unittest.TestCase):
    def test_only_verifier_identities_can_differ(self):
        saved = dict.fromkeys(verify_saved.VERIFIERS, "a" * 64)
        saved.update(stats={"successes": 1, "failures": 1}, versions=["a", "b"])
        fresh = dict(saved, auditor_sha256="b" * 64, versions=("a", "b"))
        self.assertEqual(verify_saved._compare_audits(saved, fresh),
                         {"auditor_sha256": {"saved": "a" * 64, "current": "b" * 64}})
        for bad in (dict(fresh, stats={"successes": 1, "failures": 0}),
                    dict(fresh, auditor_sha256="invalid"), dict(fresh, extra=True)):
            with self.assertRaises(ValueError):
                verify_saved._compare_audits(saved, bad)

    def test_missing_snapshot_cannot_start_collection(self):
        with TemporaryDirectory() as folder:
            base = Path(folder) / f"isaac_20261219_inspection5_{spec.LANGUAGE}"
            base.mkdir()
            audit = base / "audit.json"
            audit.write_text("{}")
            (base / "report_summary.json").write_text(json.dumps({"audit_sha256": bench_io.sha(audit)}))
            with patch.object(rollouts, "BASE", base), self.assertRaises(FileNotFoundError):
                verify_saved._check_language(spec.LANGUAGE)
            self.assertEqual({p.name for p in base.iterdir()}, {"audit.json", "report_summary.json"})

    def test_pair_output_is_always_temporary(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            reports = root / "reports"
            reports.mkdir()
            audits = []
            for lang in verify_saved.LANGUAGES:
                path = root / "runs" / f"isaac_20261219_inspection5_{lang}" / "audit.json"
                path.parent.mkdir(parents=True)
                path.write_text(lang)
                audits.append(bench_io.sha(path))
            csv = reports / f"{verify_saved.STEM}_대응시드.csv"
            csv.write_text("original")
            record = dict(audit_sha256=audits, artifacts={csv.name: bench_io.sha(csv)})
            (reports / f"{verify_saved.STEM}.json").write_text(json.dumps(record))
            outputs = []

            def changed(en, ko, output):
                self.assertFalse(output.is_relative_to(root))
                outputs.append(output)
                output.write_text("different")
                return pairs.KEYS

            with patch.object(bench_io, "ROOT", root), patch.object(pairs, "compare", changed):
                with self.assertRaisesRegex(ValueError, "CSV"):
                    verify_saved._check_pairs()
            self.assertEqual(csv.read_text(), "original")
            self.assertFalse(outputs[0].exists())
