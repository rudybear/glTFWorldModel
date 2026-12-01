"""Version-agnostic glTF document loading: ``.gltf``, GLBv2, GLBv3 / glTF 2.1.

``load_gltf`` returns a ``pygltflib.GLTF2`` for every container flavour so the
existing decode path (``episode_from_gltf``, ``read_accessor``) keeps working
unchanged. GLBv2 and ``.gltf`` go through pygltflib exactly as before. GLBv3
(which pygltflib cannot parse) is read with :mod:`gltfworld.gltf.glb`; its
JSON is handed to pygltflib and each GLB-stored buffer's bytes (explicit
``buffer.chunk`` honoured) are attached to the returned object as
``gltf._glb_buffers`` (consulted by ``gltfworld.gltf.accessors``).

pygltflib drops glTF 2.1 fields it does not model (``uniqueIds``, ``shapes``,
``node.boundingVolume``, ``buffer.chunk``, ``files``, ...). The full original
JSON is therefore kept on ``gltf._raw_json`` (all flavours that this module
loads itself) -- use :func:`raw_json` to read those fields.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import pygltflib

from gltfworld.gltf.glb import GlbError, is_glb, read_glb


def load_gltf(path: str | Path) -> pygltflib.GLTF2:
    """Load ``path`` (``.gltf``, GLBv2 or GLBv3) as a ``pygltflib.GLTF2``."""
    path = Path(path)
    head = path.read_bytes() if path.suffix.lower() == ".glb" else b""
    if not head or not is_glb(head):
        gltf = pygltflib.GLTF2.load(str(path))
        if path.suffix.lower() != ".glb":
            gltf._raw_json = json.loads(path.read_text(encoding="utf-8"))
        return gltf
    container = read_glb(head)
    if container.version == 2:
        gltf = pygltflib.GLTF2.load(str(path))
        gltf._raw_json = container.json
        return gltf
    return gltf_from_container(container)


def gltf_from_container(container) -> pygltflib.GLTF2:
    """Build a ``pygltflib.GLTF2`` from a parsed GLBv3 (or v2) container."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # dataclasses_json: optional "scene" absent
        gltf = pygltflib.GLTF2.gltf_from_json(json.dumps(container.json))  # same path as GLTF2.load
    buffers = container.all_buffer_bytes()
    gltf._glb_buffers = buffers
    gltf._raw_json = container.json
    if 0 in buffers:
        gltf.set_binary_blob(buffers[0])
    return gltf


def raw_json(gltf: pygltflib.GLTF2) -> dict[str, Any]:
    """The unfiltered JSON a document was loaded from (``{}`` for in-memory documents)."""
    return getattr(gltf, "_raw_json", {}) or {}


__all__ = ["GlbError", "gltf_from_container", "load_gltf", "raw_json"]
