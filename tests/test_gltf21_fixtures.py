"""The shared glTF 2.1 fixtures (copied from the gltf-interactivity repo).

``tests/fixtures/gltf21`` is synced by ``scripts/sync_gltf21_fixtures.py``
(source commit in ``SOURCE.json``) and driven by its ``manifest.json``: this
checks that our GLB container reader, buffer->chunk resolution, unique-ID and
shape/bounding-volume validation and the pygltflib-facing loader agree with the
expectations the other implementation recorded.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from gltfworld.gltf import glb
from gltfworld.gltf.accessors import read_accessor
from gltfworld.gltf.document import load_gltf, raw_json
from gltfworld.scene import gltf21

FIXTURES = Path(__file__).parent / "fixtures" / "gltf21"
MANIFEST = json.loads((FIXTURES / "manifest.json").read_text())
ENTRIES = {e["file"]: e for e in MANIFEST["files"]}
GLB_ENTRIES = [e for e in MANIFEST["files"] if e["file"].endswith(".glb")]
GLTF_ENTRIES = [e for e in MANIFEST["files"] if e["file"].endswith(".gltf")]


def _read(name: str) -> glb.GlbContainer:
    return glb.read_glb(FIXTURES / name)


def test_fixture_provenance_is_recorded():
    source = json.loads((FIXTURES / "SOURCE.json").read_text())
    assert len(source["source_commit"]) == 40
    assert source["spec_commit"] == MANIFEST["specCommit"] == "895b1e2a5e0016ec371449a6ab320b0888a5af76"
    assert len(source["files_sha256"]) >= len(MANIFEST["files"])


@pytest.mark.parametrize("entry", [e for e in GLB_ENTRIES if e["valid"]], ids=lambda e: e["file"])
def test_valid_glb_fixtures_match_manifest(entry):
    exp = entry["expect"]
    c = _read(entry["file"])
    if "glbVersion" in exp:
        assert c.version == exp["glbVersion"]
    if "chunkCount" in exp:
        assert len(c.chunks) == exp["chunkCount"]
    for chunk, want in zip(c.chunks, exp.get("chunks", [])):
        assert chunk.type_name == want["type"]
        assert chunk.encoding == want["encoding"]
        if "length" in want:
            assert len(chunk.data) == want["length"]
    if "mainJsonChunkIndex" in exp:
        assert c.json_chunk_index == exp["mainJsonChunkIndex"]
    for i, want in enumerate(exp.get("buffers", [])):
        assert c.buffer_chunk_index(i) == want["chunk"]
        assert len(c.buffer_bytes(i)) == want["length"] or c.json["buffers"][i]["byteLength"] == want["length"]
    assert gltf21.validate_gltf21(c.json, c) == []


def test_glbv3_basic_loads_through_pygltflib_facing_loader():
    g = load_gltf(FIXTURES / "glbv3-basic.glb")
    pos = read_accessor(g, g.meshes[0].primitives[0].attributes.POSITION)
    assert pos.shape == (3, 3)
    assert raw_json(g)["asset"]["minVersion"] == "2.1"


def test_glbv3_multichunk_reads_accessors_from_three_buffers():
    g = load_gltf(FIXTURES / "glbv3-multichunk.glb")
    prim = g.meshes[0].primitives[0]
    assert read_accessor(g, prim.attributes.POSITION).shape == (3, 3)
    assert read_accessor(g, prim.indices).shape == (3,)
    assert len(g._glb_buffers) == 3  # third buffer is the embedded JSON chunk


def test_non_json_first_glb_loads_with_explicit_chunk_zero():
    g = load_gltf(FIXTURES / "glbv3-non-json-first.glb")
    assert read_accessor(g, g.meshes[0].primitives[0].attributes.POSITION).shape == (3, 3)


def test_glbv2_container_with_2_1_json_loads():
    g = load_gltf(FIXTURES / "glbv2-with-2.1-json.glb")
    assert raw_json(g)["asset"]["version"] == "2.1"
    assert [n.get("visible") for n in raw_json(g)["nodes"][:2]] == [False, True]


def test_unknown_encoding_main_json_refused():
    with pytest.raises(glb.GlbError, match="unknown chunk encoding"):
        glb.read_glb(FIXTURES / "glbv3-unknown-encoding-main.glb")
    with pytest.raises(glb.GlbError, match="unknown chunk encoding"):
        load_gltf(FIXTURES / "glbv3-unknown-encoding-main.glb")


def test_unknown_encoding_referenced_buffer_refused():
    c = _read("glbv3-unknown-encoding.glb")
    assert [ch.encoding for ch in c.chunks] == [0, 1]
    with pytest.raises(glb.GlbError, match="unknown chunk encoding"):
        c.buffer_bytes(0)
    with pytest.raises(glb.GlbError, match="unknown chunk encoding"):
        load_gltf(FIXTURES / "glbv3-unknown-encoding.glb")


def test_unknown_encoding_unreferenced_chunk_is_ignored():
    c = _read("glbv3-unknown-encoding-unreferenced.glb")
    assert c.chunks[2].encoding == 7 and c.chunks[2].type_name == "0x58545845"
    g = load_gltf(FIXTURES / "glbv3-unknown-encoding-unreferenced.glb")
    assert read_accessor(g, g.meshes[0].primitives[0].attributes.POSITION).shape == (3, 3)


def test_embedded_external_assets_glb_has_multiple_json_chunks():
    c = _read("external-assets/asset-a-embedded.glb")
    assert c.version == 3 and len(c.chunks) == 3
    assert [ch.type_name for ch in c.chunks].count("JSON") >= 2
    # the files[] entries point at buffer views of buffers whose `chunk` is a non-main JSON chunk/BIN chunk
    for f in c.json["files"]:
        if "bufferView" in f:
            view = c.json["bufferViews"][f["bufferView"]]
            assert c.buffer_bytes(view["buffer"]) is not None


@pytest.mark.parametrize("entry", GLTF_ENTRIES, ids=lambda e: e["file"])
def test_gltf_fixtures_structural_validation_matches_manifest(entry):
    doc = json.loads((FIXTURES / entry["file"]).read_text())
    issues = gltf21.validate_gltf21(doc)
    errors = [i for i in issues if not i.startswith("warning:")]
    exp = entry["expect"]
    if entry["valid"]:
        assert errors == []
    else:
        assert errors, "expected a validation error"
        assert any(exp["errorSubstring"] in e for e in errors), (exp["errorSubstring"], errors)
    if "gltfiWarnings" in exp and "G21070" in exp["gltfiWarnings"]:
        assert any("multiple scenes" in i for i in issues)


def test_unique_ids_fixture_pointers_resolve_to_expected_elements():
    doc = json.loads((FIXTURES / "unique-ids.gltf").read_text())
    expected = ENTRIES["unique-ids.gltf"]["expect"]["uniqueIds"]
    assert gltf21.unique_id_pointers(doc) == expected
    assert gltf21.resolve_json_pointer(doc, expected["child-a_1"])["name"] == "Child A"
    assert gltf21.node_index_for_unique_id(doc, "Ünï cödé id") == 2  # non-ASCII IDs are legal


def test_shapes_fixture_core_shape_types_and_bounding_volumes():
    doc = json.loads((FIXTURES / "shapes-bounding-volumes.gltf").read_text())
    exp = ENTRIES["shapes-bounding-volumes.gltf"]["expect"]
    assert [s["type"] for s in doc["shapes"]] == exp["shapeTypes"]
    for node, want in ((int(k), v) for k, v in exp["boundingVolumes"].items()):
        bv = doc["nodes"][node]["boundingVolume"]
        assert bv["shape"] == want["shape"] and doc["shapes"][bv["shape"]]["type"] == want["type"]


def test_fixture_gltf_buffers_read_via_data_uri():
    g = load_gltf(FIXTURES / "unique-ids.gltf")
    pos = read_accessor(g, 0)
    np.testing.assert_allclose(pos[0], [-0.5, -0.5, 0.0])
