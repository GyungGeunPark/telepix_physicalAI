"""Test host dispatch without a Docker daemon, mounted credentials or GPU work."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class Launcher(unittest.TestCase):
    def setUp(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.root = tmp / "workspace with spaces" / "telepix"
        tools = self.root / "tools"
        tools.mkdir(parents=True)
        self.script = tools / "lab.sh"
        shutil.copyfile(Path(__file__).resolve().parents[1] / "tools/lab.sh", self.script)
        docker = tmp / "docker"
        docker.write_text("""#!/bin/bash
set -eu
case "$1" in
    inspect) echo "$MOUNT" ;;
    exec) printf '%s\\n' "$@" ;;
    *) exit 123 ;;
esac
""")
        docker.chmod(0o700)
        self.env = {"PATH": f"{tmp}:/usr/bin:/bin", "TELEPIX_LANG": "ko", "FIVE_RENDERERS": "1"}

    def launch(self, mount):
        return subprocess.run(["bash", self.script, self.root / "tools/doctor.py", "two words"],
                              env=dict(self.env, MOUNT=str(mount)), capture_output=True, text=True,
                              timeout=5)

    def test_workspace_and_compose_mounts(self):
        project = "/workspace/isaaclab/ust_ws/telepix"
        for source in (self.root, self.root / "tools/.."):
            result = self.launch(source)
            self.assertEqual(result.returncode, 0, result.stderr)
            args = result.stdout.splitlines()
            self.assertEqual(args[:4], ["exec", "-i", "-w", project])
            self.assertIn("TELEPIX_LANG=ko", args)
            self.assertIn("FIVE_RENDERERS=1", args)
            self.assertEqual(args[-5:], ["ust", "bash", "tools/lab.sh", project + "/tools/doctor.py", "two words"])

    def test_missing_or_foreign_mount_cannot_dispatch(self):
        for source in ("", self.root.parent):
            result = self.launch(source)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, "")
