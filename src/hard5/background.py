"""Render the tabletop with a seeded PBR surface and common UVs for its two maps.

The original workshop sky and visual geometry are kept. A texture is specified
in the scene before the first observation, and held fixed for all cameras.
"""
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from weakref import WeakKeyDictionary

ASSETS = Path(__file__).resolve().parents[2] / "assets"
MATERIALS = ("plywood", "grey_plaster", "wooden_planks", "plastered_wall_02", "concrete_floor_02")
ORIGINAL = "oak_veneer_01"
_BASE = WeakKeyDictionary()


@lru_cache(maxsize=2)
def _sources(group):
    return {r["path"]: r["sha256"] for r in json.loads((ASSETS/group/"sources.json").read_text())}


def _config(name, turns, offset):
    if name == ORIGINAL:
        group, color, roughness = "studio", "wood.jpg", "wood_r.jpg"
        if turns or any(offset):
            raise ValueError("Clean/Easy must preserve the original mapping")
    elif name in MATERIALS:
        group = "hard5"
        color = name + "_diff_1k.jpg"
        roughness = name + "_rough_1k.jpg"
    else:
        raise ValueError("Unknown material")
    if turns not in range(4) or len(offset) != 2 or not all(0 <= x < 1 for x in offset):
        raise ValueError("Invalid tabletop mapping")
    source = _sources(group)
    return dict(id=name, path=group+"/"+color, sha256=source[color],
                roughness_path=group+"/"+roughness, roughness_sha256=source[roughness],
                uv_rotation_deg=int(turns)*90, uv_offset=list(offset), uv_repeat_m=.82)


def texture(seed, hard=False):
    """Choose one of five paired maps, a quarter-turn and a sub-tile crop."""
    if not hard:
        return _config(ORIGINAL, 0, (0., 0.))
    h = sha256(f"hard5-table-v1:{int(seed)}".encode("ascii")).digest()
    slot = int.from_bytes(h[:4], "big") % len(MATERIALS)
    offset = [int.from_bytes(h[i:i+2], "big")/65536. for i in (5, 7)]
    return _config(MATERIALS[slot], h[4] % 4, offset)


@lru_cache(maxsize=16)
def _verified(path, expected, size, mtime_ns):
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise RuntimeError(f"Table texture digest mismatch at {path}")


def apply(stage, settings):
    """Set both USD texture file inputs before RTX integration. No camera overlay."""
    from pxr import Sdf, UsdShade, Vt
    import numpy as np

    turns = settings["uv_rotation_deg"] // 90
    offset = settings["uv_offset"]
    if settings != _config(settings["id"], turns, offset):
        raise ValueError("Inconsistent tabletop material")
    mesh = stage.GetPrimAtPath("/World/Body00/Batch000")
    uv = mesh.GetAttribute("primvars:st")
    mat = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()[0]
    if not mat or str(mat.GetPath()) != "/World/Looks/M0" or not uv:
        raise RuntimeError("Missing workbench UVs or material binding")
    inputs = [UsdShade.Shader.Get(stage, str(mat.GetPath()) + "/" + name).GetInput("file")
              for name in ("Wood", "Grain")]
    if stage not in _BASE:
        _BASE[stage] = (uv.Get(), [a.Get() for a in inputs])
    original_uv, original_maps = _BASE[stage]
    clean = settings["id"] == ORIGINAL
    maps = []
    for i, prefix in enumerate(("", "roughness_")):
        path = ASSETS / settings[prefix+"path"]
        st = path.stat()
        _verified(path, settings[prefix+"sha256"], st.st_size, st.st_mtime_ns)
        maps.append(original_maps[i] if clean else Sdf.AssetPath(str(path)))
        if clean and Path(maps[-1].resolvedPath) != path:
            raise RuntimeError("Unexpected base texture binding")
    for attr, material in zip(inputs, maps):
        if attr.Get().path != material.path and not attr.Set(material):
            raise RuntimeError("Failed to bind tabletop texture")
        if Path(attr.Get().resolvedPath) != Path(material.resolvedPath or material.path):
            raise RuntimeError("Wrong tabletop image resolved")
    mapping = original_uv
    if not clean:
        # Rotate around the tile origin. The repeated sampler provides wrapping.
        st = np.array(original_uv, dtype=np.float32)
        for _ in range(turns):
            st = np.column_stack((-st[:, 1], st[:, 0]))
        st += np.asarray(offset, dtype=np.float32)
        mapping = Vt.Vec2fArray.FromNumpy(st)
    if uv.Get() != mapping and (not uv.Set(mapping) or uv.Get() != mapping):
        raise RuntimeError("Failed to set workbench UVs")
