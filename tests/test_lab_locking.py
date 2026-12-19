import fcntl
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from lab_core.locking import lock
from lab_core.http import locked


class Lease(unittest.TestCase):
    def test_readers_do_not_block_each_other(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'bench.lock'
            with path.open('a') as reader:
                fcntl.flock(reader, fcntl.LOCK_SH)
                self.assertFalse(locked(path))
                with patch('lab_core.locking.time.sleep', side_effect=lambda _: reader.close()) as pause:
                    with lock(path):
                        self.assertTrue(locked(path))
                    pause.assert_called_once()
            self.assertFalse(locked(path))

    def test_real_job_stays_exclusive(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'bench.lock'
            with lock(path):
                with self.assertRaises(RuntimeError), lock(path):
                    self.fail("Two writers")
                self.assertTrue(locked(path))
