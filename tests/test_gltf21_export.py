"""Opt-in glTF 2.1 export (gltfworld.scene.gltf21) + GLBv3 + uniqueIds.

2.0 stays the default and byte-identical; 2.1 adds uniqueIds, core shapes +
boundingVolume (alongside KHR_implicit_shapes), and a split static/time-series
buffer layout in GLBv3 BIN chunks -- and everything still decodes through the
unchanged ``episode_from_gltf``.
"""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest
from conftest import REPO_ROOT, make_sample_episode
from jsonschema import Draft202012Validator
from referencing import Registry, Resource

from gltfworld.cli import main as cli_main
from gltfworld.gltf import glb
from gltfworld.gltf.accessors import read_accessor
from gltfworld.gltf.document import load_gltf, raw_json
from gltfworld.scene import gltf21
from gltfworld.scene.contract import episode_to_tensors
from gltfworld.scene.convert import episode_to_gltf, load_episode, save_episode
from gltfworld.scene.gltf21 import Gltf21Options


SCHEMA_DIR = REPO_ROOT / "docs" / "schemas" / "gltf21"


def _registry() -> Registry:
    resources = []
    for path in sorted(SCHEMA_DIR.glob("*.schema.json")):
        schema = json.loads(path.read_text())
        resources.append((schema["$id"], Resource.from_contents(schema)))
    return Registry().with_resources(resources)


def _articulated_episode(kind="door"):
    pytest.importorskip("mujoco")
    from gltfworld.datagen.articulated import sample_articulated_scene, simulate_articulated
    from gltfworld.scene.episode import Episode

    sampled = sample_articulated_scene(3, kind=kind)
    return Episode(scene=sampled.scene, series=simulate_articulated(sampled, T=12, record_hz=30.0))


def _assert_episodes_equal(a, b):
    assert [o.object_id for o in a.scene.objects] == [o.object_id for o in b.scene.objects]
    for name in ("times", "poses", "lin_vel", "ang_vel", "actions", "pose_var", "joint_pos"):
        x, y = getattr(a.series, name), getattr(b.series, name)
        assert (x is None) == (y is None), name
        if x is not None:
            np.testing.assert_array_equal(x, y, err_msg=name)
    for oa, ob in zip(a.scene.objects, b.scene.objects):
        assert (oa.shape, oa.is_static, oa.category) == (ob.shape, ob.is_static, ob.category)
        np.testing.assert_array_equal(oa.size, ob.size)


def _assert_nested_equal(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            _assert_nested_equal(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            _assert_nested_equal(x, y)
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b)
    else:
        assert a == b


# --- 2.0 default is untouched ------------------------------------------------------


def test_default_export_is_glb2_bytes_identical_to_the_pygltflib_path(tmp_path):
    ep = make_sample_episode()
    ref, out = tmp_path / "ref.glb", tmp_path / "out.glb"
    episode_to_gltf(ep).save_binary(str(ref))
    save_episode(ep, out)
    save_episode(ep, tmp_path / "explicit.glb", gltf_version="2.0")
    assert out.read_bytes() == ref.read_bytes() == (tmp_path / "explicit.glb").read_bytes()
    assert glb.glb_version(out.read_bytes()) == 2
    doc = glb.read_glb(out).json
    assert doc["asset"]["version"] == "2.0" and "minVersion" not in doc["asset"]
    assert not {"uniqueIds", "shapes"} & doc.keys()
    assert all("boundingVolume" not in n for n in doc["nodes"])


def test_unsupported_version_rejected(tmp_path):
    with pytest.raises(ValueError, match="gltf_version"):
        save_episode(make_sample_episode(), tmp_path / "x.glb", gltf_version="3.0")


# --- 2.1 structure -----------------------------------------------------------------


def test_glb21_container_and_chunk_layout(tmp_path):
    ep = make_sample_episode()
    path = tmp_path / "ep21.glb"
    save_episode(ep, path, gltf_version="2.1")
    raw = path.read_bytes()
    magic, version, length = struct.unpack_from("<IIQ", raw, 0)
    assert (magic, version, length) == (0x46546C67, 3, len(raw))
    c = glb.read_glb(raw)
    assert [ch.type_name for ch in c.chunks] == ["JSON", "BIN", "BIN"]
    assert c.json["asset"]["version"] == "2.1" and c.json["asset"]["minVersion"] == "2.1"
    assert [b.get("chunk") for b in c.json["buffers"]] == [1, 2]  # explicit references
    assert [b["byteLength"] for b in c.json["buffers"]] == [len(c.chunks[1].data), len(c.chunks[2].data)]
    assert c.json["scene"] == 0 and len(c.json["scenes"]) == 1  # multi-scene is deprecated; we never emit it
    assert gltf21.validate_gltf21(c.json, c) == []


def test_split_buffers_separate_static_geometry_from_time_series():
    ep = make_sample_episode()
    doc, buffers = gltf21.episode_to_gltf21(ep)
    assert len(buffers) == 2 and [b["byteLength"] for b in doc["buffers"]] == [len(b) for b in buffers]
    mesh_accessors = {
        a for m in doc["meshes"] for p in m["primitives"] for a in [*p["attributes"].values(), p["indices"]]
    }
    for i, acc in enumerate(doc["accessors"]):
        want = gltf21.BUFFER_STATIC if i in mesh_accessors else gltf21.BUFFER_SERIES
        assert doc["bufferViews"][acc["bufferView"]]["buffer"] == want, i
    # every view is inside its buffer and 4-byte aligned
    for view in doc["bufferViews"]:
        assert view["byteOffset"] % 4 == 0
        assert view["byteOffset"] + view["byteLength"] <= doc["buffers"][view["buffer"]]["byteLength"]
    assert doc["extras"]["rwm_gltf21"]["buffer_layout"] == ["static_geometry", "time_series"]


@pytest.mark.parametrize(
    "suffix,options",
    [
        (".glb", Gltf21Options()),
        (".glb", Gltf21Options(split_buffers=False)),
        (".glb", Gltf21Options(glb_version=2)),
        (".gltf", Gltf21Options()),
        (".gltf", Gltf21Options(split_buffers=False)),
    ],
    ids=["glb3-split", "glb3-single", "glb2-container", "gltf-split", "gltf-single"],
)
def test_21_roundtrip_decodes_with_unchanged_decoder(tmp_path, suffix, options):
    ep = make_sample_episode()
    path = tmp_path / f"ep{suffix}"
    save_episode(ep, path, gltf_version="2.1", options=options)
    _assert_episodes_equal(ep, load_episode(path))
    # and identical to what the 2.0 path decodes
    save_episode(ep, tmp_path / "ref.glb")
    _assert_episodes_equal(load_episode(tmp_path / "ref.glb"), load_episode(path))


def test_glb2_container_with_split_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="GLBv3"):
        save_episode(make_sample_episode(), tmp_path / "x.glb", "2.1", Gltf21Options(glb_version=2, split_buffers=True))


def test_glb2_container_carries_single_buffer_without_chunk_property(tmp_path):
    path = tmp_path / "x.glb"
    save_episode(make_sample_episode(), path, "2.1", Gltf21Options(glb_version=2))
    c = glb.read_glb(path)
    assert c.version == 2 and len(c.chunks) == 2 and "chunk" not in c.json["buffers"][0]


def test_closed_loop_tensors_identical_after_21_roundtrip(tmp_path):
    """render-input -> perception/dynamics tensors -> glTF: the 2.1 file feeds the same contract."""
    ep = make_sample_episode()
    path = tmp_path / "ep.glb"
    save_episode(ep, path, gltf_version="2.1")
    loaded = load_episode(path)
    _assert_nested_equal(episode_to_tensors(ep), episode_to_tensors(loaded))
    # re-emit the loaded episode as 2.0 and as 2.1 (the loop's "inference emits glTF" hop)
    save_episode(loaded, tmp_path / "again20.glb")
    save_episode(ep, tmp_path / "orig20.glb")
    assert (tmp_path / "again20.glb").read_bytes() == (tmp_path / "orig20.glb").read_bytes()
    save_episode(loaded, tmp_path / "again21.glb", gltf_version="2.1")
    assert (tmp_path / "again21.glb").read_bytes() == path.read_bytes()


def test_loaded_21_document_exposes_raw_fields_pygltflib_drops(tmp_path):
    path = tmp_path / "ep.glb"
    save_episode(make_sample_episode(), path, gltf_version="2.1")
    g = load_gltf(path)
    raw = raw_json(g)
    assert "uniqueIds" in raw and "shapes" in raw and "boundingVolume" in raw["nodes"][0]
    assert not hasattr(g, "uniqueIds")  # pygltflib models none of it: raw_json is the way in


# --- schema validation (draft 2.1 schemas, JSON Schema 2020-12) ----------------------


def _validate_schema(doc):
    validator = Draft202012Validator(json.loads((SCHEMA_DIR / "glTF.schema.json").read_text()), registry=_registry())
    errors = sorted(validator.iter_errors(doc), key=lambda e: list(map(str, e.path)))
    assert not errors, [(list(e.path), e.message[:120]) for e in errors[:5]]


def test_sample_episode_validates_against_draft_21_schemas(tmp_path):
    path = tmp_path / "ep.glb"
    save_episode(make_sample_episode(), path, gltf_version="2.1")
    _validate_schema(glb.read_glb(path).json)


@pytest.mark.parametrize("kind", ["door", "drawer"])
def test_articulated_episode_21(tmp_path, kind):
    ep = _articulated_episode(kind)
    path = tmp_path / "art.glb"
    save_episode(ep, path, gltf_version="2.1")
    c = glb.read_glb(path)
    _validate_schema(c.json)
    assert gltf21.validate_gltf21(c.json, c) == []
    _assert_episodes_equal(ep, load_episode(path))
    ids = gltf21.unique_id_pointers(c.json)
    for art in ep.scene.articulations:
        j = art.joint_index
        node = c.json["nodes"][gltf21.node_index_for_unique_id(c.json, f"joint_{j}")]
        assert "joint" in node["extensions"]["KHR_physics_rigid_bodies"]  # the node that instantiates the joint
        assert ids[f"joint_def_{j}"].endswith(f"/physicsJoints/{j}")
        assert gltf21.node_index_for_unique_id(c.json, f"joint_{j}_anchor_base") != gltf21.node_index_for_unique_id(
            c.json, f"joint_{j}_anchor_part"
        )


# --- unique IDs --------------------------------------------------------------------


def test_unique_ids_cover_every_entity_and_resolve():
    ep = make_sample_episode()
    doc, _ = gltf21.episode_to_gltf21(ep)
    assert gltf21.validate_unique_ids(doc) == []
    ids = gltf21.unique_id_pointers(doc)
    assert len(ids) == len(doc["uniqueIds"])  # keys of a JSON object: unique by construction
    for obj in ep.scene.objects:
        uid = gltf21.object_unique_id(obj.object_id)
        node = doc["nodes"][gltf21.node_index_for_unique_id(doc, uid)]
        assert node["extras"]["rwm"]["object_id"] == obj.object_id
        assert gltf21.unique_id_for_object(doc, obj.object_id) == uid
    for uid, pointer in ids.items():
        assert gltf21.unique_id_error(uid) is None
        gltf21.resolve_json_pointer(doc, pointer)
    body_pointers = [ids[gltf21.object_unique_id(o.object_id)] for o in ep.scene.objects]
    assert len(set(body_pointers)) == len(body_pointers)
    assert {"episode", "camera", "pose_animation", "state_series"} <= ids.keys()


def test_unique_ids_are_stable_across_episodes_and_prefixable():
    a, _ = gltf21.episode_to_gltf21(make_sample_episode(n_objects=3))
    b, _ = gltf21.episode_to_gltf21(make_sample_episode(n_objects=2))
    assert set(b["uniqueIds"]) <= set(a["uniqueIds"])  # same object_id -> same ID
    assert gltf21.unique_id_pointers(a)["obj_1"] == gltf21.unique_id_pointers(b)["obj_1"]
    p, _ = gltf21.episode_to_gltf21(make_sample_episode(), Gltf21Options(id_prefix="ep0007-"))
    assert "ep0007-obj_1" in p["uniqueIds"] and "obj_1" not in p["uniqueIds"]
    assert gltf21.validate_unique_ids(p) == []
    with pytest.raises(ValueError, match="forbidden character"):
        gltf21.episode_to_gltf21(make_sample_episode(), Gltf21Options(id_prefix="ep.7/"))


@pytest.mark.parametrize("ch", list("\"#*,.:|?@<>{}[]/\\%") + ["\x00", "\x1f", "\x7f", "\x9f", "\n"])
def test_forbidden_unique_id_characters(ch):
    assert "forbidden character" in gltf21.unique_id_error(f"a{ch}b")
    assert gltf21.unique_id_error(gltf21.sanitize_unique_id(f"a{ch}b")) is None


@pytest.mark.parametrize("uid", ["obj_1", "a-b_c", "Ünï cödé id", "ep0007-obj_12", " spaced ", "~~", "1", "日本語"])
def test_valid_unique_ids(uid):
    assert gltf21.unique_id_error(uid) is None


def test_unique_id_validation_errors():
    assert gltf21.unique_id_error("") is not None
    base = {"nodes": [{}], "uniqueIds": {}}
    assert gltf21.validate_unique_ids(base)  # empty uniqueIds object is invalid (minProperties 1)
    assert "does not resolve" in gltf21.validate_unique_ids({"nodes": [{}], "uniqueIds": {"a": {"pointer": "/nodes/3"}}})[0]
    assert gltf21.validate_unique_ids({"nodes": [{}], "uniqueIds": {"a": {"pointer": ""}}})
    assert gltf21.validate_unique_ids({"uniqueIds": {"a": {"pointer": "/uniqueIds/a"}}})
    assert gltf21.validate_unique_ids({"nodes": [{}], "uniqueIds": {"a": {"pointer": "/nodes/0"}}}) == []
    assert gltf21.resolve_json_pointer({"a/b": {"~": [5]}}, "/a~1b/~0/0") == 5


# --- shapes + bounding volumes -----------------------------------------------------


def test_core_shapes_duplicate_khr_implicit_shapes_and_bounding_volumes_enclose_meshes():
    ep = make_sample_episode()
    doc, buffers = gltf21.episode_to_gltf21(ep)
    khr = doc["extensions"]["KHR_implicit_shapes"]["shapes"]
    assert doc["shapes"][: len(khr)] == khr  # value-identical duplicate, same indices
    assert "KHR_implicit_shapes" in doc["extensionsUsed"]  # colliders still reference the extension's array
    for node in doc["nodes"]:
        if "mesh" not in node:
            continue
        shape = doc["shapes"][node["boundingVolume"]["shape"]]
        assert shape["type"] in ("box", "sphere")
        pos = doc["accessors"][doc["meshes"][node["mesh"]]["primitives"][0]["attributes"]["POSITION"]]
        lo, hi = np.array(pos["min"]), np.array(pos["max"])
        if shape["type"] == "box":
            half = np.array(shape["box"]["size"]) / 2.0
            assert np.all(lo >= -half - 1e-4) and np.all(hi <= half + 1e-4)
        else:
            r = shape["sphere"]["radius"]
            corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            assert np.all(np.linalg.norm(corners, axis=1) <= r * np.sqrt(3) + 1e-4)
            assert np.all(np.abs(lo) <= r + 1e-4) and np.all(np.abs(hi) <= r + 1e-4)
    types = {s["type"] for s in doc["shapes"]}
    assert {"box", "sphere", "cylinder"} <= types  # the cylinder collider also gets an enclosing box volume
    assert gltf21.validate_gltf21(doc) == []


def test_bounding_volume_rejects_non_box_sphere():
    doc = {"shapes": [{"type": "capsule", "capsule": {}}], "nodes": [{"boundingVolume": {"shape": 0}}]}
    assert any("box or sphere" in e for e in gltf21.validate_gltf21(doc))
    assert any("not a valid index" in e for e in gltf21.validate_gltf21({"nodes": [{"boundingVolume": {"shape": 4}}]}))


# --- CLI / datagen -------------------------------------------------------------------


def test_cli_convert_and_validate_21(tmp_path, capsys):
    src, dst = tmp_path / "a.glb", tmp_path / "b.glb"
    save_episode(make_sample_episode(), src)
    assert cli_main(["convert", str(src), str(dst), "--gltf-version", "2.1"]) == 0
    assert glb.glb_version(dst.read_bytes()) == 3
    assert cli_main(["validate", str(dst)]) == 0
    assert "glTF 2.1 structural" in capsys.readouterr().err
    back = tmp_path / "c.glb"
    assert cli_main(["convert", str(dst), str(back), "--gltf-version", "2.0"]) == 0
    assert back.read_bytes() == src.read_bytes()


def test_generate_dataset_21_opt_in(tmp_path):
    pytest.importorskip("mujoco")
    from gltfworld.datagen.generate import generate_dataset

    r20 = generate_dataset(tmp_path / "v20", 1, 5, steps=6)
    r21 = generate_dataset(tmp_path / "v21", 1, 5, steps=6, gltf_version="2.1")
    assert glb.glb_version(r20.episode_paths[0].read_bytes()) == 2
    assert glb.glb_version(r21.episode_paths[0].read_bytes()) == 3
    assert "gltf_version" not in json.loads(r20.manifest_path.read_text())
    assert json.loads(r21.manifest_path.read_text())["gltf_version"] == "2.1"
    _assert_episodes_equal(load_episode(r20.episode_paths[0]), load_episode(r21.episode_paths[0]))
