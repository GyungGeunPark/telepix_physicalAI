"""Install the two Git LFS Clean bundles into a new GPU lab without replacing user runs."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "release/clean-v1"
LANGUAGES = ("en", "ko")
GROUPS = ("data", "video", "models")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify_archive(path, spec):
    check(path.resolve() == path and path.is_file() and 0 < spec["size"] < 2_000_000_000
          and path.stat().st_size == spec["size"] and digest(path) == spec["sha256"],
          f"{path.name} 다운로드를 확인하세요. 저장소에서 git lfs pull을 실행하세요.")


def materialize(path, spec, output):
    """Allow only regular data files in a new private directory. Never restore archive modes."""
    count = 0
    with tarfile.open(path, "r:") as archive:
        for item in archive:
            relative = Path(item.name)
            check(item.isfile() and not relative.is_absolute() and ".." not in relative.parts
                  and relative.parts[:1] in (("clean",), ("source",))
                  and relative.suffix in (".py", ".sh", ".json", ".mp4", ".npz", ".pt", ".safetensors")
                  and not item.sparse, f"허용되지 않은 항목 · {item.name}")
            target = output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(item) as source, target.open("xb") as dest:
                shutil.copyfileobj(source, dest, 1024 * 1024)
            count += 1
    check(count == spec["files"], f"{path.name} 파일 수 오류")


def supply_assets(folder, project):
    # CAD and texture files belong to the private runtime. Use its exact published versions.
    source = folder / "source"
    for name, expected in json.loads((source / "SHA256.json").read_bytes()).items():
        check(not Path(name).is_absolute() and ".." not in Path(name).parts, "자산 경로 오류")
        target = source / name
        if name.startswith(("assets/", "runs/isaac_probe/assets/")):
            asset = project / name
            check(asset.resolve() == asset and asset.is_file() and digest(asset) == expected,
                  f"전용 런타임 자산의 버전을 확인하세요 · {name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as dest, asset.open("rb") as src:
                shutil.copyfileobj(src, dest)
        check(digest(target) == expected, f"수집 원본 불일치 · {name}")


def install(mode, *, root=ROOT, release=RELEASE):
    index = release / "index.json"
    runs = root / "runs"
    folders = {lang: runs / f"isaac_20261219_inspection5_{lang}" for lang in LANGUAGES}
    if mode == "auto" and not index.is_file():
        print("Clean 배포본이 없습니다. 기존 볼륨을 사용합니다.")
        return
    check(index.is_file() and index.resolve() == index, "Clean 배포 색인이 없습니다.")
    specs = json.loads(index.read_bytes())
    check(set(specs) == {f"{lang}-{group}.tar" for lang in LANGUAGES for group in GROUPS},
          "Clean 배포 파일 목록이 다릅니다.")
    if mode == "auto" and any(
            not (release / name).is_file() or (release / name).stat().st_size < 1024 for name in specs):
        print("Git LFS 다운로드를 건너뛰었습니다. git lfs pull 후 install 명령을 실행하세요.")
        return
    if mode == "verify":
        for name, info in specs.items():
            verify_archive(release / name, info)
        print("Clean 배포본 6개 · 용량과 SHA-256 일치")
        return
    runs.mkdir(exist_ok=True)
    check(runs.resolve() == runs, "실행 경로를 확인하세요.")
    with (runs / ".web-job.lock").open("a") as web, (runs / ".robust.lock").open("a") as cli:
        for handle in (web, cli):
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        missing = {}
        for lang, dest in folders.items():
            if dest.is_symlink() or dest.exists():
                print(f"{lang} · 기존 경로 보존 · {dest.name}")
            else:
                missing[lang] = dest
        if not missing:
            return
        with TemporaryDirectory(dir=runs, prefix=".clean-install-") as tmp:
            for lang in missing:
                for group in GROUPS:
                    name = f"{lang}-{group}.tar"
                    verify_archive(release / name, specs[name])
                    materialize(release / name, specs[name], Path(tmp) / lang)
                supply_assets(Path(tmp) / lang, root)
            for lang, dest in missing.items():
                check(not dest.exists() and not dest.is_symlink(), "기존 실행 경로가 생겼습니다.")
                (Path(tmp) / lang).rename(dest)
                print(f"{lang} · 시범 275개, 영상 385개, 체크포인트 4개 설치 완료")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("auto", "verify", "install"))
    try:
        install(parser.parse_args().mode)
    except (OSError, ValueError, KeyError, tarfile.TarError) as exc:
        raise SystemExit(f"Clean 자료 확인 실패 · {exc}") from None
