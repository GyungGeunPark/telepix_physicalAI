"""Compute current laboratory metrics directly from the on-disk evaluation ledgers."""
from functools import lru_cache
from pathlib import Path
from lab_core.http import _finite, _json, _public_file
MODELS = {"act": "ACT", "diffusion": "Diffusion Policy", "pi05": "π0.5", "groot": "GR00T N1.7"}
POPULATIONS = {"clean": "Clean 시범"}
VARIANTS = {"easy": "Easy", "hard": "Hard"}
CLUTTER_COUNTS = tuple(range(4))
@lru_cache(maxsize=66)
def _ledger(path: Path):
    """Retain only the latest revision of each of the manifest and all model ledgers."""
    @lru_cache(maxsize=1)
    def read(stamp, inode):
        return _json(path.parent, path.name)
    return read


def _rows(base, rel, key):
    path = _public_file(base, rel)
    if path:
        try:
            st = path.stat()
            rows = _ledger(path)(st.st_mtime_ns, st.st_ino).get(key)
            if isinstance(rows, list):
                return [r for r in rows if isinstance(r, dict) and type(r.get("seed")) is int]
        except OSError:
            pass
    return []


def _eval(base, variant, model, task):
    rows = _rows(base, f"{variant}/eval/{model}/{task}.json", "rows")
    return [r for r in rows if type(r.get("success")) is bool and _finite(r.get("ps"))
            and r.get("task", task) == task and r.get("variant", variant) == variant
            and r.get("model", model) == model]


def _score(rows):
    n = len(rows)
    ok = sum(r["success"] for r in rows)
    # Failed and unfinished trials stay in PS and SR but have no completion time.
    times = [r["completion_s"] for r in rows if r["success"] and _finite(r.get("completion_s"))
             and 0 < r["completion_s"] <= 7.2]
    return {"n": n, "ok": ok, "timed": len(times),
            "mean_completion_s": sum(times) / len(times) if times else None,
            "ps": sum(r["ps"] for r in rows) / n if n else None,
            "sr": 100 * ok / n if n else None}


def _scores(rows):
    result = _score(rows)
    result["clutter"] = {count: _score([r for r in rows if r.get("level", 0) == count])
                         for count in CLUTTER_COUNTS}
    return result


