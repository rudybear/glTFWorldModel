"""Opt-in glTF 2.1 (draft) export of an ``Episode``: ``episode -> 2.1 JSON + buffers``.

Default output of gltfworld remains glTF 2.0 (``gltfworld.scene.convert``);
nothing here runs unless a caller asks for ``gltf_version="2.1"``. Pinned
spec: KhronosGroup/glTF ``draft-2.1`` @ ``895b1e2a5e0016ec371449a6ab320b0888a5af76``
(``specification/2.1``); schemas vendored under ``docs/schemas/gltf21/``.

The 2.1 document is the *same* episode the 2.0 codec produces (so
``episode_from_gltf`` decodes it unchanged -- the closed loop keeps working)
with these 2.1-only additions applied on top of the 2.0 JSON:

- ``asset.version == asset.minVersion == "2.1"``.
- ``uniqueIds`` (Specification.adoc "Unique IDs"): one stable, charset-valid
  ID per simulated entity (``obj_{object_id}``), per articulation joint
  (``joint_{k}``, its two attachment-frame pivot nodes and the shared
  ``physicsJoints`` definition), the camera, lights, the episode scene, the
  pose animation and the ``RWM_state_series`` root.
- Core root ``shapes`` + per-body ``node.boundingVolume``. KHR_physics_rigid_bodies
  in the pinned draft (eoineoineoin/glTF_Physics @ 9dc61cb) still points its
  ``collider.geometry.shape`` at the *KHR_implicit_shapes* array, so the colliders
  keep using that extension, and the same shapes are ALSO emitted as core
  ``shapes`` (indices ``0..n_collider_shapes-1`` are value-identical to
  ``KHR_implicit_shapes.shapes``; extra box shapes enclosing cylinders are
  appended for bounding volumes, which core restricts to ``box``/``sphere``).
  This duplication is deliberate; see docs/GAP_REPORT_2_1.md.
- Buffer layout: by default two buffers -- static geometry (mesh attributes
  and indices) and the per-episode time series (animation time/outputs and
  every ``RWM_state_series`` accessor) -- each in its own GLBv3 BIN chunk,
  referenced explicitly through ``buffer.chunk``. The 2.0 single-buffer
  layout (one BIN chunk) is available through ``split_buffers=False``.
"""

from __future__ import annotations

import base64
import copy
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gltfworld.ext import khr_physics, rwm
from gltfworld.gltf import glb
from gltfworld.scene.episode import Episode

GLTF_VERSION_21 = "2.1"
SPEC_PIN_21 = "895b1e2a5e0016ec371449a6ab320b0888a5af76"

# Specification.adoc "Unique IDs" / uniqueIds.schema.json propertyNames pattern.
_UID_FORBIDDEN = re.compile("[\"#*,.:|?@<>{}\\[\\]/\\\\%\\u0000-\\u001F\\u007F-\\u009F]")
_VERSION_RE = re.compile(r"^(0|[1-9][0-9]{0,8})\.(0|[1-9][0-9]{0,8})$")

BUFFER_STATIC = 0
BUFFER_SERIES = 1


@dataclass(frozen=True)
class Gltf21Options:
    """Knobs for the 2.1 export.

    ``glb_version``: container for ``.glb`` output (3 = GLBv3, 2 = a GLBv2
    container around 2.1 JSON, single BIN chunk only).
    ``split_buffers``: ``None`` = auto (split for GLBv3 / ``.gltf``, single
    buffer for GLBv2); ``True``/``False`` force it (``True`` with GLBv2 is an error).
    ``id_prefix``: prepended to every unique ID (e.g. ``"ep0042-"``) when IDs
    must also be distinct across episodes; default is none, so the ID of a
    body is stable across episodes whenever its ``object_id`` is.
    """

    glb_version: int = 3
    split_buffers: bool | None = None
    id_prefix: str = ""


# --- unique IDs ------------------------------------------------------------------


def unique_id_error(uid: str) -> str | None:
    """``None`` if ``uid`` is a valid glTF 2.1 unique ID, else why not."""
    if not isinstance(uid, str) or uid == "":
        return "unique ID must be a non-empty string"
    m = _UID_FORBIDDEN.search(uid)
    if m:
        return f"unique ID {uid!r} contains forbidden character {m.group(0)!r}"
    return None


def sanitize_unique_id(text: str) -> str:
    """Replace forbidden characters with ``_`` (never returns an empty string)."""
    out = _UID_FORBIDDEN.sub("_", text)
    return out or "_"


def object_unique_id(object_id: int, prefix: str = "") -> str:
    return f"{prefix}obj_{int(object_id)}"


def joint_unique_id(joint_index: int, prefix: str = "") -> str:
    return f"{prefix}joint_{int(joint_index)}"


def resolve_json_pointer(doc: Any, pointer: str) -> Any:
    """Resolve an RFC 6901 pointer; raises ``KeyError`` when it does not resolve."""
    if pointer == "":
        return doc
    if not pointer.startswith("/"):
        raise KeyError(pointer)
    cur = doc
    for raw in pointer[1:].split("/"):
        token = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(cur, list):
            if not re.fullmatch(r"0|[1-9][0-9]*", token) or int(token) >= len(cur):
                raise KeyError(pointer)
            cur = cur[int(token)]
        elif isinstance(cur, dict):
            if token not in cur:
                raise KeyError(pointer)
            cur = cur[token]
        else:
            raise KeyError(pointer)
    return cur


def unique_id_pointers(doc: dict[str, Any]) -> dict[str, str]:
    """``{uid: json pointer}`` of a document's ``uniqueIds`` (``{}`` if absent)."""
    return {uid: entry["pointer"] for uid, entry in (doc.get("uniqueIds") or {}).items()}


def validate_unique_ids(doc: dict[str, Any]) -> list[str]:
    """Structural errors in ``doc['uniqueIds']`` per the draft (empty list == valid)."""
    errors: list[str] = []
    ids = doc.get("uniqueIds")
    if ids is None:
        return errors
    if not isinstance(ids, dict) or not ids:
        return ["uniqueIds must be a non-empty object"]
    for uid, entry in ids.items():
        err = unique_id_error(uid)
        if err:
            errors.append(err)
        pointer = entry.get("pointer") if isinstance(entry, dict) else None
        if not isinstance(pointer, str) or pointer == "":
            errors.append(f"unique ID {uid!r}: pointer must be a non-empty string")
            continue
        if re.match(r"^/uniqueIds(?:/|$)", pointer):
            errors.append(f"unique ID {uid!r}: pointer must not point into uniqueIds")
            continue
        try:
            resolve_json_pointer(doc, pointer)
        except KeyError:
            errors.append(f"unique ID {uid!r}: pointer {pointer!r} does not resolve to an element of the asset")
    return errors


# --- structural 2.1 validation (no jsonschema needed) -----------------------------


def validate_gltf21(doc: dict[str, Any], container: glb.GlbContainer | None = None) -> list[str]:
    """Cheap structural checks for the 2.1 features gltfworld emits/reads.

    Not a replacement for the Khronos validator (which is 2.0-only): version
    grammar, ``uniqueIds``, core ``shapes``/``boundingVolume`` references,
    single-scene advice, and (with ``container``) buffer->chunk references.
    """
    errors = validate_unique_ids(doc)
    asset = doc.get("asset") or {}
    for key in ("version", "minVersion"):
        if key in asset and not _VERSION_RE.match(str(asset[key])):
            errors.append(f"asset.{key} {asset[key]!r} does not match the version grammar")
    shapes = doc.get("shapes") or []
    for i, shape in enumerate(shapes):
        t = shape.get("type")
        for other in ("box", "capsule", "convexMesh", "cylinder", "mesh", "plane", "sphere"):
            if other in shape and t in {"box", "capsule", "convexMesh", "cylinder", "mesh", "plane", "sphere"} and other != t:
                errors.append(f"shapes[{i}]: type {t!r} must not define a {other!r} sub-object")
    for n, node in enumerate(doc.get("nodes") or []):
        if "externalAsset" in node and "mesh" in node:
            errors.append(f"nodes[{n}] defines externalAsset and mesh")
        bv = node.get("boundingVolume")
        if bv is None:
            continue
        idx = bv.get("shape")
        if not isinstance(idx, int) or not 0 <= idx < len(shapes):
            errors.append(f"nodes[{n}].boundingVolume.shape {idx!r} is not a valid index into shapes")
        elif shapes[idx].get("type") not in ("box", "sphere"):
            errors.append(f"nodes[{n}].boundingVolume.shape {idx} must be a box or sphere shape")
    scenes = doc.get("scenes") or []
    if len(scenes) > 1 or doc.get("scene", 0) != 0:
        errors.append("warning: multiple scenes / scene != 0 are deprecated in glTF 2.1")
    if container is not None:
        for i, buf in enumerate(doc.get("buffers") or []):
            try:
                container.buffer_bytes(i)
            except glb.GlbError as exc:
                errors.append(f"buffers[{i}]: {exc}")
            if "chunk" in buf and "uri" in buf:
                errors.append(f"buffers[{i}] defines both chunk and uri")
    return errors


# --- export ---------------------------------------------------------------------


def _bounding_shape(obj) -> tuple[str, dict[str, Any]]:
    """(key, core shape dict) of the box/sphere that encloses ``obj``'s geometry."""
    if obj.shape == "sphere":
        return "sphere", {"type": "sphere", "sphere": {"radius": float(obj.size[0])}}
    if obj.shape == "box":
        return "box", {"type": "box", "box": {"size": [float(v) * 2.0 for v in obj.size]}}
    if obj.shape == "cylinder":
        r = float(max(obj.size[0], obj.size[2]))
        h = float(obj.size[1])
        return "box", {"type": "box", "box": {"size": [2.0 * r, 2.0 * h, 2.0 * r]}}
    raise ValueError(f"unknown shape {obj.shape!r}")


def _classify_views(doc: dict[str, Any]) -> dict[int, int]:
    """bufferView index -> BUFFER_STATIC (mesh vertex/index data) or BUFFER_SERIES (everything else)."""
    static_accessors: set[int] = set()
    for mesh in doc.get("meshes", []):
        for prim in mesh.get("primitives", []):
            static_accessors.update(prim.get("attributes", {}).values())
            if "indices" in prim:
                static_accessors.add(prim["indices"])
    view_group: dict[int, int] = {}
    for i, acc in enumerate(doc.get("accessors", [])):
        if "bufferView" not in acc:
            continue
        group = BUFFER_STATIC if i in static_accessors else BUFFER_SERIES
        # a view shared by static and series accessors stays static (never happens here)
        view_group[acc["bufferView"]] = min(group, view_group.get(acc["bufferView"], group))
    for v in range(len(doc.get("bufferViews", []))):
        view_group.setdefault(v, BUFFER_STATIC)
    return view_group


def _split_buffers(doc: dict[str, Any], blob: bytes) -> list[bytes]:
    """Repack the single 2.0 blob into [static, series] buffers, rewriting bufferViews in place."""
    groups = _classify_views(doc)
    blobs = [bytearray(), bytearray()]
    for v, view in enumerate(doc.get("bufferViews", [])):
        target = blobs[groups[v]]
        target += b"\x00" * (-len(target) % 4)
        start = view.get("byteOffset", 0)
        data = blob[start : start + view["byteLength"]]
        view["buffer"] = groups[v]
        view["byteOffset"] = len(target)
        target += data
    for b in blobs:
        b += b"\x00" * (-len(b) % 4)
    return [bytes(b) for b in blobs]


def episode_to_gltf21(ep: Episode, options: Gltf21Options | None = None) -> tuple[dict[str, Any], list[bytes]]:
    """Encode ``ep`` as a glTF 2.1 document: ``(json_dict, [buffer bytes, ...])``.

    Buffers carry no ``uri``/``chunk`` yet; :func:`save_episode_21` adds the
    container-specific reference. ``buffer_bytes[i]`` belongs to ``buffers[i]``.
    """
    from gltfworld.scene.convert import episode_to_gltf  # local: avoid import cycle

    options = options or Gltf21Options()
    gltf = episode_to_gltf(ep)
    doc: dict[str, Any] = json.loads(gltf.to_json())
    blob = gltf.binary_blob() or b""
    prefix = options.id_prefix
    prefix_error = unique_id_error(prefix + "x")
    if prefix and prefix_error:
        raise ValueError(f"invalid id_prefix {prefix!r}: {prefix_error}")

    asset = doc.setdefault("asset", {})
    asset["version"] = GLTF_VERSION_21
    asset["minVersion"] = GLTF_VERSION_21

    nodes = doc["nodes"]
    node_by_object: dict[int, int] = {}
    camera_nodes: list[int] = []
    light_nodes: list[int] = []
    for i, node in enumerate(nodes):
        r = (node.get("extras") or {}).get("rwm") or {}
        if "object_id" in r:
            node_by_object[int(r["object_id"])] = i
        if "camera" in node:
            camera_nodes.append(i)
        if "KHR_lights_punctual" in (node.get("extensions") or {}):
            light_nodes.append(i)

    # --- core shapes (duplicate of KHR_implicit_shapes) + bounding volumes ---
    shapes: list[dict[str, Any]] = copy.deepcopy(
        (doc.get("extensions") or {}).get(khr_physics.EXT_IMPLICIT_SHAPES, {}).get("shapes", [])
    )
    n_collider_shapes = len(shapes)
    appended: dict[str, int] = {}
    for obj in ep.scene.objects:
        node = nodes[node_by_object[obj.object_id]]
        collider_shape = node["extensions"][khr_physics.EXT_RIGID_BODIES]["collider"]["geometry"]["shape"]
        _, bshape = _bounding_shape(obj)
        if shapes[collider_shape]["type"] == bshape["type"] and shapes[collider_shape][bshape["type"]] == bshape[bshape["type"]]:
            bv_index = collider_shape
        else:
            key = json.dumps(bshape, sort_keys=True)
            if key not in appended:
                appended[key] = len(shapes)
                shapes.append(bshape)
            bv_index = appended[key]
        node["boundingVolume"] = {"shape": bv_index}
    doc["shapes"] = shapes

    # --- unique IDs ---
    uids: dict[str, dict[str, str]] = {}

    def add(name: str, pointer: str) -> None:
        uid = prefix + name
        err = unique_id_error(uid)
        if err:
            raise ValueError(err)
        if uid in uids:
            raise ValueError(f"duplicate unique ID {uid!r}")
        uids[uid] = {"pointer": pointer}

    add("episode", "/scenes/0")
    for obj in ep.scene.objects:
        add(f"obj_{int(obj.object_id)}", f"/nodes/{node_by_object[obj.object_id]}")
    for i in camera_nodes:
        add("camera" if len(camera_nodes) == 1 else f"camera_{i}", f"/nodes/{i}")
    for k, i in enumerate(light_nodes):
        add(f"light_{k}", f"/nodes/{i}")
    by_name = {n.get("name"): i for i, n in enumerate(nodes)}
    for art in ep.scene.articulations:
        j = art.joint_index
        add(f"joint_{j}", f"/nodes/{by_name[f'joint_anchor_part_{j}']}")
        add(f"joint_{j}_anchor_base", f"/nodes/{by_name[f'joint_anchor_base_{j}']}")
        add(f"joint_{j}_anchor_part", f"/nodes/{by_name[f'joint_anchor_part_{j}']}")
    for k in range(len((doc.get("extensions") or {}).get(khr_physics.EXT_RIGID_BODIES, {}).get("physicsJoints", []))):
        add(f"joint_def_{k}", f"/extensions/{khr_physics.EXT_RIGID_BODIES}/physicsJoints/{k}")
    if doc.get("animations"):
        add("pose_animation", "/animations/0")
    if rwm.EXT_STATE_SERIES in (doc.get("extensions") or {}):
        add("state_series", f"/extensions/{rwm.EXT_STATE_SERIES}")
    doc["uniqueIds"] = uids

    # --- buffers ---
    split = options.split_buffers
    if split is None:
        split = options.glb_version != 2
    if split:
        buffers = _split_buffers(doc, blob)
        doc["buffers"] = [{"byteLength": len(b)} for b in buffers]
        layout = ["static_geometry", "time_series"]
    else:
        buffers = [blob]
        doc["buffers"] = [{"byteLength": len(blob)}]
        layout = ["all"]
    root_extras = doc.setdefault("extras", {})
    root_extras["rwm_gltf21"] = {"spec_pin": SPEC_PIN_21, "buffer_layout": layout, "id_prefix": prefix}
    return doc, buffers


def encode_episode_21(ep: Episode, path_suffix: str = ".glb", options: Gltf21Options | None = None) -> bytes:
    """Serialize a 2.1 episode: GLB bytes for ``.glb``, UTF-8 JSON (data-URI buffers) otherwise."""
    options = options or Gltf21Options()
    if options.glb_version not in (2, 3):
        raise ValueError("glb_version must be 2 or 3")
    if options.glb_version == 2 and options.split_buffers:
        raise ValueError("split_buffers=True needs GLBv3 (GLBv2 allows a single BIN chunk) or a .gltf output")
    doc, buffers = episode_to_gltf21(ep, options)
    if path_suffix.lower() == ".glb":
        if options.glb_version == 3:
            for i, buf in enumerate(doc["buffers"]):
                buf["chunk"] = i + 1  # explicit reference (spec: SHOULD be explicit in 2.1)
        chunks = [glb.json_chunk(doc)] + [glb.bin_chunk(b) for b in buffers]
        return glb.write_glb(chunks, version=options.glb_version)
    for buf, data in zip(doc["buffers"], buffers):
        buf["uri"] = "data:application/octet-stream;base64," + base64.b64encode(data).decode("ascii")
    return json.dumps(doc, indent=2, ensure_ascii=False).encode("utf-8")


def save_episode_21(ep: Episode, path: str | Path, options: Gltf21Options | None = None) -> None:
    """Write ``ep`` as a glTF 2.1 ``.glb`` (GLBv3 by default) or ``.gltf`` (data-URI buffers) file."""
    path = Path(path)
    path.write_bytes(encode_episode_21(ep, path.suffix, options))


def unique_id_for_object(doc: dict[str, Any], object_id: int, prefix: str = "") -> str | None:
    """The unique ID of a body in a loaded 2.1 JSON document, or ``None``."""
    uid = object_unique_id(object_id, prefix)
    return uid if uid in (doc.get("uniqueIds") or {}) else None


def node_index_for_unique_id(doc: dict[str, Any], uid: str) -> int:
    """Resolve ``uid`` to a node index (``KeyError`` if unknown or not a node pointer)."""
    pointer = doc["uniqueIds"][uid]["pointer"]
    m = re.fullmatch(r"/nodes/(0|[1-9][0-9]*)", pointer)
    if not m:
        raise KeyError(f"unique ID {uid!r} does not point at a node ({pointer})")
    return int(m.group(1))


__all__ = [
    "BUFFER_SERIES",
    "BUFFER_STATIC",
    "GLTF_VERSION_21",
    "Gltf21Options",
    "SPEC_PIN_21",
    "encode_episode_21",
    "episode_to_gltf21",
    "joint_unique_id",
    "node_index_for_unique_id",
    "object_unique_id",
    "resolve_json_pointer",
    "sanitize_unique_id",
    "save_episode_21",
    "unique_id_error",
    "unique_id_for_object",
    "unique_id_pointers",
    "validate_gltf21",
    "validate_unique_ids",
]
