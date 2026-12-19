"""Asset construction and diagnostics for the original studio.

The recorded renderer and USD builder import studio_sapien, studio_scene
and studio_parts by basename. Limit that compatibility path to processes
that actually open this optional studio.
"""
import sys
from pathlib import Path

_folder = str(Path(__file__).resolve().parent)
if _folder not in sys.path:
    sys.path.append(_folder)
