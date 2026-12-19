"""Use tiny archives in place of real Git LFS files."""
import io
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
from unittest import TestCase
from tools import clean_release as clean


class CleanImport(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.release = self.root / "release"
        self.release.mkdir()
        self.files = {}
        for lang in clean.LANGUAGES:
            for group in clean.GROUPS:
                name = f"{lang}-{group}.tar"
                path = self.release / name
                with tarfile.open(path, "w") as stream:
                    item = tarfile.TarInfo("source/SHA256.json" if group == "data" else f"clean/{group}/stub.json")
                    item.size = 2
                    stream.addfile(item, io.BytesIO(b"{}"))
                self.files[name] = dict(size=path.stat().st_size,sha256=clean.digest(path),files=1)
        (self.release / "index.json").write_text(json.dumps(self.files))
        self.en = self.root / "runs/isaac_20261219_inspection5_en"
        self.ko = self.root / "runs/isaac_20261219_inspection5_ko"

    def install(self, command="install"):
        clean.install(command, root=self.root, release=self.release)

    def test_preserve_existing_lab(self):
        self.en.mkdir(parents=True)
        (self.en / "keep").write_bytes(b"unchanged")
        self.install()
        self.assertEqual((self.en / "keep").read_bytes(),b"unchanged")
        self.assertFalse((self.en / "clean").exists())
        self.assertEqual((self.ko / "clean/video/stub.json").read_bytes(), b"{}")
        self.install("auto")

    def test_unfetched_pointer_and_changed_bytes(self):
        file = self.release / "ko-video.tar"
        original = file.read_bytes()
        file.write_bytes(b"version https://git-lfs.github.com/spec/v1")
        self.install("auto")
        self.assertFalse(self.en.exists())
        with self.assertRaises(ValueError):
            self.install()
        file.write_bytes(b"!" + original[1:])
        with self.assertRaises(ValueError):
            self.install()
        self.assertFalse(self.en.exists() or self.ko.exists())

    def test_no_path_escape_or_links(self):
        path = self.root / "archive.tar"
        for filename, kind in [("clean/../../leak.py",tarfile.REGTYPE),("clean/evil.py",tarfile.SYMTYPE),
                               ("source/temp.py",tarfile.LNKTYPE),("outside.py",tarfile.REGTYPE)]:
            with tarfile.open(path,"w") as stream:
                item=tarfile.TarInfo(filename)
                item.type=kind
                stream.addfile(item)
            with self.assertRaises(ValueError):
                clean.materialize(path,dict(files=1),self.root / "output")
        self.assertFalse((self.root / "leak.py").exists())
