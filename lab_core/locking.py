"""Shared process leases for the paired labs and their manual workers."""
from contextlib import contextmanager
import fcntl
import time


def claim(handle):
    """Allow a transient status reader to finish, never queue behind a long job."""
    for delay in (.002, .006, .015, None):
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            if delay is None:
                raise
            time.sleep(delay)


@contextmanager
def lock(path):
    with path.open("a") as handle:
        try:
            claim(handle)
        except BlockingIOError:
            raise RuntimeError(f"이미 실행 중입니다 {path.parent.name}") from None
        yield
