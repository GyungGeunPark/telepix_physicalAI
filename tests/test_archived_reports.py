"""Only complete, sealed local publications or the exact archived runs can pass."""
from contextlib import redirect_stdout
import hashlib
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import bench_io
from bench_io import dump, sha
from inspection5 import pairs, provenance, verify_saved


class ArchivedReports(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.object(bench_io, "ROOT", self.root))
        self.enterContext(patch.object(provenance, "ROOT", self.root))
        self.output = self.enterContext(redirect_stdout(StringIO()))

    def test_evidence_receipt_and_complete_restoration(self):
        names = list(provenance.ARCHIVED_EVIDENCE)
        self.assertEqual(len(names), 8)
        sealed = {k: hashlib.sha256(k.encode()).hexdigest() for k in names}
        self.enterContext(patch.object(provenance, "ARCHIVED_EVIDENCE", sealed))
        self.assertEqual(provenance.evidence(), sealed)
        self.assertIn("SHA-256", self.output.getvalue())
        for i, key in enumerate(names):
            path = self.root / "history" / key.removeprefix("runs/")
            dump(path, key.encode())
            if i < len(names) - 1:
                with self.assertRaisesRegex(ValueError, "Incomplete"):
                    provenance.evidence()
        self.assertEqual(provenance.evidence(), sealed)
        path.write_bytes(b"altered")
        with self.assertRaisesRegex(ValueError, "archive receipt"):
            provenance.evidence()

    def test_missing_symlink_target_is_not_an_archived_file(self):
        (self.root / "history").symlink_to(self.root / "missing")
        with self.assertRaisesRegex(ValueError, "link"):
            provenance.evidence()

    def test_archived_index_checks_active_launcher_not_stray_file(self):
        old = self.root / "saved/ust.sh"
        launcher = self.root / "tools/lab.sh"
        stray = self.root / "ust.sh"
        index = old.parent / "SHA256.json"
        dump(old, b"historical")
        dump(launcher, b"active")
        dump(stray, b"historical")
        dump(index, {"ust.sh": sha(old)})
        self.enterContext(patch.object(provenance, "INDEXES", {sha(index)}))
        self.enterContext(patch.object(provenance, "MIGRATED", {"ust.sh": (sha(old), sha(launcher))}))
        for key in ("tools/lab.sh", "ust.sh"):
            self.assertEqual(provenance.verify_source(index, [key]), sha(index))
        launcher.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "active source"):
            provenance.verify_source(index, ["tools/lab.sh"])

    def _runs(self):
        audits = []
        for lang in ("en", "ko"):
            path = self.root / "runs" / f"isaac_20261219_inspection5_{lang}" / "audit.json"
            dump(path, lang.encode())
            audits.append(sha(path))
        self.enterContext(patch.object(verify_saved, "ARCHIVED_AUDITS", tuple(audits)))
        digest = hashlib.sha256(b"paired rows").hexdigest()
        self.enterContext(patch.object(verify_saved, "ARCHIVED_CSV", digest))

        def regenerate(en, ko, output):
            output.write_bytes(b"paired rows")
            return pairs.KEYS

        self.enterContext(patch.object(pairs, "compare", regenerate))
        return path

    def test_archived_csv_needs_both_original_audits_and_identical_generated_bytes(self):
        audit = self._runs()
        verify_saved._check_pairs()
        self.assertIn("archive_receipt", self.output.getvalue())
        self.assertFalse((self.root / "reports").exists())
        with patch.object(verify_saved, "ARCHIVED_CSV", "a" * 64):
            with self.assertRaisesRegex(ValueError, "CSV"):
                verify_saved._check_pairs()
        audit.write_bytes(b"other experiment")
        with self.assertRaisesRegex(ValueError, "archive receipt"):
            verify_saved._check_pairs()

    def test_partial_or_linked_publication_cannot_fall_back(self):
        self._runs()
        path = self.root / "reports" / f"{verify_saved.STEM}_대응시드.csv"
        dump(path, b"paired rows")
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            verify_saved._check_pairs()
        path.with_name(verify_saved.STEM + ".json").symlink_to(self.root / "absent")
        with self.assertRaisesRegex(ValueError, "link"):
            verify_saved._check_pairs()
