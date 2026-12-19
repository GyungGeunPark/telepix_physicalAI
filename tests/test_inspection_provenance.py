"""Fail closed on unregistered substitutions in the current and archived sources."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from bench_io import dump, load, sha
from inspection5 import provenance as registry
from inspection5.__main__ import record_audit
from inspection5.verify_saved import VERIFIERS


class Provenance(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.object(registry, "ROOT", self.root))
        self.key = "bench_io.py"
        self.code = self.root / "src" / self.key
        self.index = self.root / "saved/SHA256.json"
        self.copy = self.index.parent / self.key
        for name in ("provenance", "release_hashes"):
            dump(self.root / f"inspection5/{name}.py", b"verifier")
        dump(self.code, b"current")
        dump(self.copy, b"released")
        dump(self.index, {self.key: sha(self.copy)})
        self.enterContext(patch.object(registry, "INDEXES", {sha(self.index)}))
        moved = {self.key: (sha(self.copy), sha(self.code))}
        self.enterContext(patch.object(registry, "MIGRATED", moved))

    def check(self):
        return registry.verify_source(self.index, [self.key])

    def test_approved_move_requires_identical_published_index(self):
        self.assertEqual(sha(self.index), self.check())
        self.index.write_bytes(self.index.read_bytes() + b" ")
        with self.assertRaises(ValueError):
            self.check()

    def test_both_source_copies_are_checked(self):
        for f in (self.code, self.copy):
            old = f.read_bytes()
            f.write_bytes(b"unexpected")
            with self.assertRaises(ValueError):
                self.check()
            f.write_bytes(old)

    def test_fresh_capture_records_its_own_sources(self):
        index = self.root / "manual/SHA256.json"
        stamp = registry.verify_source(index, [self.key], write=True)
        self.assertEqual(load(index)[self.key], sha(self.code))
        self.assertIn("inspection5/provenance.py", load(index))
        self.assertEqual(stamp, registry.verify_source(index, [self.key]))
        self.code.write_bytes(b"released")
        with self.assertRaises(ValueError):
            registry.verify_source(index, [self.key], write=True)
        self.assertEqual(stamp, sha(index))

    def test_ambiguous_paths_are_denied(self):
        for key in ("../src/bench_io.py", str(self.code)):
            with self.assertRaises(ValueError):
                registry.source_path(key)
        self.code.unlink()
        self.code.symlink_to(self.copy)
        with self.assertRaises(ValueError):
            self.check()

    def test_rerun_cannot_replace_a_published_audit(self):
        audit = self.root / "audit.json"
        data = dict.fromkeys(VERIFIERS, "a" * 64)
        data["attempts"] = 8
        record_audit(self.root, data)
        old = sha(audit)
        dump(self.root / "report_summary.json", {"audit_sha256": old})
        record_audit(self.root, dict(data, auditor_sha256="b" * 64))
        with self.assertRaises(ValueError):
            record_audit(self.root, dict(data, attempts=7))
        self.assertEqual(sha(audit), old)
