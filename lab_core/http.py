"""Small HTTP, file and job helpers shared by the language adapters."""
import json
import math


class RequestError(ValueError):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def _public_file(folder, name):
    try:
        path = (folder / name).resolve()
        if path.is_relative_to(folder.resolve()) and path.is_file():
            return path
    except (OSError, RuntimeError, ValueError):
        pass
    return None


def _json(folder, name):
    path = _public_file(folder, name)
    if path:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, ValueError):
            pass
    return {}


def _tail(folder, name):
    path = _public_file(folder, name)
    if not path:
        return ""
    try:
        with path.open("rb") as fh:
            fh.seek(max(0, path.stat().st_size - 8192))
            return fh.read(8192).decode("utf-8", "replace")
    except OSError:
        return ""


def locked(path):
    """Observe the CLI's advisory lock without acquiring a lease for the worker."""
    import fcntl
    try:
        with path.open("rb") as fh:
            fcntl.flock(fh, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except FileNotFoundError:
        return False
    except BlockingIOError:
        return True
    return False


def cli_busy(runs):
    if locked(runs / ".robust.lock"):
        return True
    return any(locked(folder / "bench.lock") for folder in runs.glob("isaac_*")
               if folder.is_dir() and not folder.is_symlink())


def _finite(n):
    return type(n) in (int, float) and math.isfinite(n)


def _reap(process, log_path):
    code = process.wait()
    with log_path.open("a", encoding="utf-8") as log:
        print(f"\n웹 작업 종료 코드 {code}", file=log)
