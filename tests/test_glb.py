"""GLBv2 / GLBv3 container reader + writer (gltfworld.gltf.glb).

Layout rules under test come from the pinned glTF 2.1 draft
(KhronosGroup/glTF draft-2.1 @ 895b1e2, Specification.adoc "GLB File Format
Specification"): u64 sizes, 16-byte chunk headers carrying chunkEncoding, 8-byte
chunk alignment with padding outside chunkLength, multiple BIN/JSON chunks,
non-JSON chunks before the main JSON, refusal of unknown encodings.
"""

from __future__ import annotations

import json
import struct

import pytest

from gltfworld.gltf import glb
from gltfworld.gltf.glb import CHUNK_BIN, CHUNK_JSON, GlbChunk, GlbError


def _doc(**extra):
    return {"asset": {"version": "2.1", "minVersion": "2.1"}, **extra}


def _v3_bytes(chunks: list[tuple[int, int, bytes]], pad: bytes = b"\x00") -> bytes:
    """Hand-assemble a GLBv3 straight from the spec (independent of the writer under test)."""
    body = b""
    for i, (ctype, enc, data) in enumerate(chunks):
        body += struct.pack("<IIQ", ctype, enc, len(data)) + data
        if i != len(chunks) - 1:
            body += pad * (-(16 + len(body)) % 8)
    return struct.pack("<IIQ", 0x46546C67, 3, 16 + len(body)) + body


def test_writer_matches_hand_assembled_v3_layout():
    j = json.dumps(_doc(), separators=(",", ":")).encode()
    bins = [b"\x01\x02\x03", b"abcdefghij"]  # lengths 3 and 10: both need padding
    data = glb.write_glb([GlbChunk(CHUNK_JSON, j), GlbChunk(CHUNK_BIN, bins[0]), GlbChunk(CHUNK_BIN, bins[1])], 3)
    assert data == _v3_bytes([(CHUNK_JSON, 0, j), (CHUNK_BIN, 0, bins[0]), (CHUNK_BIN, 0, bins[1])])
    magic, version, length = struct.unpack_from("<IIQ", data, 0)
    assert (magic, version, length) == (0x46546C67, 3, len(data))


def test_v3_padding_is_outside_chunk_length_and_zero_and_omitted_after_last_chunk():
    j = b'{"asset":{"version":"2.1"}}'  # 27 bytes -> not a multiple of 8
    data = glb.write_glb([GlbChunk(CHUNK_JSON, j), GlbChunk(CHUNK_BIN, b"12345")], 3)
    ctype, enc, clen = struct.unpack_from("<IIQ", data, 16)
    assert (ctype, enc, clen) == (CHUNK_JSON, 0, len(j))  # chunkLength excludes padding, no whitespace padding of JSON
    pad = -(16 + 16 + len(j)) % 8
    assert pad > 0
    assert data[32 + len(j) : 32 + len(j) + pad] == b"\x00" * pad
    assert (32 + len(j) + pad) % 8 == 0
    # the last chunk (5 bytes) is NOT padded
    assert len(data) == 32 + len(j) + pad + 16 + 5


@pytest.mark.parametrize("sizes", [[0], [1], [7], [8], [9], [3, 5, 13, 0, 8]])
def test_v3_round_trip_various_lengths(sizes):
    chunks = [glb.json_chunk(_doc())] + [GlbChunk(CHUNK_BIN, bytes(range(n % 251)) * 1 + b"\xff" * (n // 251)) for n in sizes]
    out = glb.read_glb(glb.write_glb(chunks, 3))
    assert out.version == 3
    assert [(c.type, c.encoding, c.data) for c in out.chunks] == [(c.type, c.encoding, c.data) for c in chunks]
    assert out.json == _doc()
    assert out.json_chunk_index == 0


def test_v2_round_trip_pads_to_four_with_spaces_and_zeros():
    j = glb.json_chunk(_doc(extras={"n": 1}))
    data = glb.write_glb([j, GlbChunk(CHUNK_BIN, b"abcde")], 2)
    assert struct.unpack_from("<III", data, 0) == (0x46546C67, 2, len(data))
    assert len(data) % 4 == 0
    out = glb.read_glb(data)
    assert out.version == 2
    assert out.json == _doc(extras={"n": 1})
    assert out.chunks[0].data.endswith(b" ") or len(j.data) % 4 == 0
    assert out.chunks[1].data == b"abcde\x00\x00\x00"  # padding is part of the v2 chunkLength
    # byteLength-trimming hides it again
    c = glb.read_glb(glb.write_glb([glb.json_chunk(_doc(buffers=[{"byteLength": 5}])), GlbChunk(CHUNK_BIN, b"abcde")], 2))
    assert c.buffer_bytes(0) == b"abcde"


def test_v2_writer_rejects_v3_only_features():
    with pytest.raises(GlbError):
        glb.write_glb([glb.json_chunk(_doc()), GlbChunk(CHUNK_BIN, b"a"), GlbChunk(CHUNK_BIN, b"b")], 2)
    with pytest.raises(GlbError):
        glb.write_glb([glb.json_chunk(_doc()), GlbChunk(CHUNK_BIN, b"a", encoding=1)], 2)
    with pytest.raises(GlbError):
        glb.write_glb([GlbChunk(CHUNK_BIN, b"a"), glb.json_chunk(_doc())], 2)


def test_multichunk_buffers_explicit_chunk_references():
    doc = _doc(buffers=[{"byteLength": 4, "chunk": 1}, {"byteLength": 3, "chunk": 3}, {"byteLength": 2, "uri": "x.bin"}])
    chunks = [glb.json_chunk(doc), GlbChunk(CHUNK_BIN, b"AAAA"), GlbChunk(CHUNK_JSON, b'{"embedded":true}'), GlbChunk(CHUNK_BIN, b"BBB")]
    c = glb.read_glb(glb.write_glb(chunks, 3))
    assert c.buffer_bytes(0) == b"AAAA"
    assert c.buffer_bytes(1) == b"BBB"
    assert c.buffer_bytes(2) is None  # URI-backed
    assert c.chunk_bytes(2) == b'{"embedded":true}'  # a buffer may even point at a (non-main) JSON chunk
    assert set(c.all_buffer_bytes()) == {0, 1}


def test_implicit_buffer_zero_is_chunk_one_and_must_be_bin():
    c = glb.read_glb(glb.write_glb([glb.json_chunk(_doc(buffers=[{"byteLength": 3}])), GlbChunk(CHUNK_BIN, b"xyz")], 3))
    assert c.buffer_chunk_index(0) == 1 and c.buffer_bytes(0) == b"xyz"
    bad = glb.read_glb(glb.write_glb([glb.json_chunk(_doc(buffers=[{"byteLength": 3}])), GlbChunk(CHUNK_JSON, b"{}   ")], 3))
    with pytest.raises(GlbError, match="not a BIN chunk"):
        bad.buffer_bytes(0)
    # a non-first buffer with neither chunk nor uri has undefined data -> no chunk
    two = glb.read_glb(glb.write_glb([glb.json_chunk(_doc(buffers=[{"byteLength": 1, "chunk": 1}, {"byteLength": 1}])), GlbChunk(CHUNK_BIN, b"z")], 3))
    assert two.buffer_chunk_index(1) is None


def test_buffer_longer_than_chunk_is_rejected():
    c = glb.read_glb(glb.write_glb([glb.json_chunk(_doc(buffers=[{"byteLength": 9, "chunk": 1}])), GlbChunk(CHUNK_BIN, b"abc")], 3))
    with pytest.raises(GlbError, match="exceeds"):
        c.buffer_bytes(0)


def test_non_json_chunk_may_precede_main_json_in_v3_only():
    chunks = [GlbChunk(CHUNK_BIN, b"1234"), glb.json_chunk(_doc(buffers=[{"byteLength": 4, "chunk": 0}]))]
    c = glb.read_glb(glb.write_glb(chunks, 3))
    assert c.json_chunk_index == 1
    assert c.buffer_bytes(0) == b"1234"


def test_first_json_chunk_is_the_main_one():
    chunks = [glb.json_chunk(_doc(extras={"main": True})), glb.json_chunk(_doc(extras={"main": False}))]
    assert glb.read_glb(glb.write_glb(chunks, 3)).json["extras"]["main"] is True


def test_unknown_encoding_on_main_json_is_refused():
    data = _v3_bytes([(CHUNK_JSON, 7, b'{"asset":{"version":"2.1"}}')])
    with pytest.raises(GlbError, match="unknown chunk encoding"):
        glb.read_glb(data)


def test_unknown_encoding_on_other_chunk_loads_but_refuses_data_access():
    j = json.dumps(_doc(buffers=[{"byteLength": 3, "chunk": 1}, {"byteLength": 3, "chunk": 2}])).encode()
    data = _v3_bytes([(CHUNK_JSON, 0, j), (CHUNK_BIN, 1, b"zip"), (CHUNK_BIN, 0, b"ok!")])
    c = glb.read_glb(data)
    assert [ch.encoding for ch in c.chunks] == [0, 1, 0]
    assert c.buffer_bytes(1) == b"ok!"  # unrelated chunks stay usable
    with pytest.raises(GlbError, match="unknown chunk encoding"):
        c.buffer_bytes(0)
    with pytest.raises(GlbError, match="unknown chunk encoding"):
        c.chunk_bytes(1)


def test_unknown_chunk_type_is_carried_through():
    chunks = [glb.json_chunk(_doc()), GlbChunk(0x58545845, b"hello")]
    c = glb.read_glb(glb.write_glb(chunks, 3))
    assert c.chunks[1].type_name == "0x58545845" and c.chunks[1].data == b"hello"


def test_trailing_and_inter_chunk_padding_may_hold_any_bytes():
    j = b'{"asset":{"version":"2.1"}}'
    data = _v3_bytes([(CHUNK_JSON, 0, j), (CHUNK_BIN, 0, b"abc")], pad=b"\xAB")
    data = data + b"\x00\x00"  # junk after the last chunk is not valid -> length mismatch
    with pytest.raises(GlbError, match="length mismatch"):
        glb.read_glb(data)
    ok = _v3_bytes([(CHUNK_JSON, 0, j), (CHUNK_BIN, 0, b"abc")], pad=b"\xAB")
    assert glb.read_glb(ok).chunks[1].data == b"abc"


@pytest.mark.parametrize(
    "mutate,match",
    [
        (lambda b: b[:4] + struct.pack("<I", 9) + b[8:], "unsupported GLB container version"),
        (lambda b: b"nope" + b[4:], "not a GLB"),
        (lambda b: b[:-1], "length mismatch"),
        (lambda b: b[:8] + struct.pack("<Q", (1 << 63) | len(b)) + b[16:], "most significant bit"),
        (lambda b: b[:24] + struct.pack("<Q", 1 << 63) + b[32:], "most significant bit"),
        (lambda b: b[:24] + struct.pack("<Q", 10_000) + b[32:], "out of bounds"),
    ],
)
def test_malformed_v3_is_rejected(mutate, match):
    good = glb.write_glb([glb.json_chunk(_doc()), GlbChunk(CHUNK_BIN, b"abcd")], 3)
    with pytest.raises(GlbError, match=match):
        glb.read_glb(mutate(good))


def test_missing_json_chunk_and_bad_json_rejected():
    with pytest.raises(GlbError, match="missing JSON"):
        glb.read_glb(_v3_bytes([(CHUNK_BIN, 0, b"abcd")]))
    with pytest.raises(GlbError, match="not valid JSON"):
        glb.read_glb(_v3_bytes([(CHUNK_JSON, 0, b"{nope")]))


def test_is_glb_and_version_helpers(tmp_path):
    data = glb.write_glb([glb.json_chunk(_doc())], 3)
    assert glb.is_glb(data) and glb.glb_version(data) == 3
    assert not glb.is_glb(b'{"asset":{}}')
    p = tmp_path / "x.glb"
    p.write_bytes(data)
    assert glb.read_glb(p).json == _doc()
