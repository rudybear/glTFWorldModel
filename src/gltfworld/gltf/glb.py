"""Binary glTF container reader/writer for GLBv2 and GLBv3 (glTF 2.1 draft).

pygltflib only understands GLBv2 (one JSON chunk + at most one BIN chunk,
u32 sizes) and silently drops every glTF 2.1 field it doesn't model
(``uniqueIds``, ``shapes``, ``node.boundingVolume``, ``buffer.chunk``, ...).
This module is the small container layer gltfworld needs to carry 2.1
assets; it deals in raw chunks and plain JSON dicts and never touches
pygltflib.

Layout, per the pinned draft (KhronosGroup/glTF ``draft-2.1`` @ 895b1e2,
``specification/2.1/Specification.adoc`` "GLB File Format Specification"):

GLBv2::

    u32 magic 'glTF' | u32 version=2 | u32 length
    chunk*: u32 chunkLength | u32 chunkType | data   (4-byte aligned)

GLBv3::

    u32 magic 'glTF' | u32 version=3 | u64 length
    chunk*: u32 chunkType | u32 chunkEncoding | u64 chunkLength | data | pad
    (chunk start 8-byte aligned; 1..7 pad bytes between chunks are NOT part
    of chunkLength; no padding is required after the last chunk)

Rules implemented (Specification.adoc, GLB section):

- The first JSON chunk is the main glTF JSON (GLBv3: non-JSON chunks may
  precede it; further JSON chunks are opaque payload for ``buffer.chunk``/
  ``files``).
- ``chunkEncoding`` != 0 means "needs decoding"; clients MUST refuse to load
  such chunks, and MUST refuse a file whose *main JSON* chunk has an unknown
  encoding. Here: the main JSON raises :class:`GlbError` at parse time; other
  unknown-encoding chunks are carried opaquely and raise only when their bytes
  are requested (:meth:`GlbContainer.chunk_bytes` / ``buffer_bytes``).
- ``length`` / ``chunkLength`` MSB must be 0 (u63).

Buffer -> chunk mapping (Specification.adoc "GLB-stored Buffer"): an explicit
``buffer.chunk`` wins; otherwise buffer 0 without ``uri`` implicitly means
chunk 1 (which must then be a BIN chunk); any other buffer without ``chunk``/
``uri`` has undefined data.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

GLB_MAGIC = 0x46546C67  # 'glTF'
CHUNK_JSON = 0x4E4F534A  # 'JSON'
CHUNK_BIN = 0x004E4942  # 'BIN\0'
ENCODING_PLAIN = 0

_MSB64 = 1 << 63


class GlbError(ValueError):
    """Malformed GLB, or a chunk/encoding this reader must refuse to load."""


@dataclass
class GlbChunk:
    type: int
    data: bytes
    # GLBv3 only; GLBv2 chunks are always plain.
    encoding: int = ENCODING_PLAIN

    @property
    def type_name(self) -> str:
        return {CHUNK_JSON: "JSON", CHUNK_BIN: "BIN"}.get(self.type, f"0x{self.type:08X}")


@dataclass
class GlbContainer:
    version: int  # 2 or 3
    chunks: list[GlbChunk] = field(default_factory=list)
    json_chunk_index: int = 0
    json: dict[str, Any] = field(default_factory=dict)  # parsed main JSON

    def chunk_bytes(self, index: int) -> bytes:
        """Bytes of chunk ``index``; refuses unknown chunk encodings."""
        try:
            chunk = self.chunks[index]
        except IndexError:
            raise GlbError(f"GLB has no chunk {index}") from None
        if chunk.encoding != ENCODING_PLAIN:
            raise GlbError(f"GLB chunk {index} has unknown chunk encoding 0x{chunk.encoding:X}; refusing to load")
        return chunk.data

    def buffer_chunk_index(self, buffer_index: int) -> int | None:
        """GLB chunk index holding buffer ``buffer_index`` (``None`` if URI-backed or no GLB source)."""
        buffers = self.json.get("buffers") or []
        if not 0 <= buffer_index < len(buffers):
            raise GlbError(f"no buffers[{buffer_index}]")
        buf = buffers[buffer_index]
        if isinstance(buf.get("chunk"), int):
            return buf["chunk"]
        if buffer_index == 0 and "uri" not in buf:
            return 1
        return None

    def buffer_bytes(self, buffer_index: int) -> bytes | None:
        """Data of buffer ``buffer_index`` from the GLB, trimmed to ``byteLength``; ``None`` if URI-backed."""
        chunk_index = self.buffer_chunk_index(buffer_index)
        if chunk_index is None:
            return None
        buf = self.json["buffers"][buffer_index]
        explicit = isinstance(buf.get("chunk"), int)
        if chunk_index >= len(self.chunks):
            raise GlbError(f"buffers[{buffer_index}] references missing GLB chunk {chunk_index}")
        if not explicit and self.chunks[chunk_index].type != CHUNK_BIN:
            raise GlbError(f"buffers[0] implicitly references chunk 1, which is not a BIN chunk")
        data = self.chunk_bytes(chunk_index)
        byte_length = buf.get("byteLength")
        if isinstance(byte_length, int):
            if byte_length > len(data):
                raise GlbError(
                    f"buffers[{buffer_index}].byteLength ({byte_length}) exceeds chunk {chunk_index} length ({len(data)})"
                )
            return data[:byte_length]
        return data

    def all_buffer_bytes(self) -> dict[int, bytes]:
        """``{buffer_index: bytes}`` for every GLB-stored buffer (URI-backed buffers omitted)."""
        out: dict[int, bytes] = {}
        for i in range(len(self.json.get("buffers") or [])):
            data = self.buffer_bytes(i)
            if data is not None:
                out[i] = data
        return out


# --- reading --------------------------------------------------------------------


def is_glb(data: bytes) -> bool:
    return len(data) >= 12 and struct.unpack_from("<I", data, 0)[0] == GLB_MAGIC


def glb_version(data: bytes) -> int:
    if not is_glb(data):
        raise GlbError("not a GLB (bad magic)")
    return struct.unpack_from("<I", data, 4)[0]


def read_glb(source: bytes | str | Path) -> GlbContainer:
    """Parse a GLBv2 or GLBv3 byte string / file into a :class:`GlbContainer`."""
    data = bytes(source) if isinstance(source, (bytes, bytearray, memoryview)) else Path(source).read_bytes()
    if len(data) < 12 or struct.unpack_from("<I", data, 0)[0] != GLB_MAGIC:
        raise GlbError("not a GLB (bad magic)")
    version = struct.unpack_from("<I", data, 4)[0]
    if version == 2:
        container = _read_v2(data)
    elif version == 3:
        container = _read_v3(data)
    else:
        raise GlbError(f"unsupported GLB container version {version} (expected 2 or 3)")
    _parse_main_json(container)
    return container


def _read_v2(data: bytes) -> GlbContainer:
    (length,) = struct.unpack_from("<I", data, 8)
    if length != len(data):
        raise GlbError(f"GLB length mismatch: header {length}, actual {len(data)}")
    chunks: list[GlbChunk] = []
    offset = 12
    while offset < length:
        if offset + 8 > length:
            raise GlbError("GLB chunk header out of bounds")
        chunk_len, chunk_type = struct.unpack_from("<II", data, offset)
        start = offset + 8
        end = start + chunk_len
        if end > length:
            raise GlbError("GLB chunk out of bounds")
        chunks.append(GlbChunk(chunk_type, data[start:end]))
        offset = end
    return GlbContainer(version=2, chunks=chunks)


def _read_v3(data: bytes) -> GlbContainer:
    if len(data) < 16:
        raise GlbError("GLB too short for a version 3 header")
    (length,) = struct.unpack_from("<Q", data, 8)
    if length & _MSB64:
        raise GlbError("GLB length has its most significant bit set")
    if length != len(data):
        raise GlbError(f"GLB length mismatch: header {length}, actual {len(data)}")
    chunks: list[GlbChunk] = []
    offset = 16
    while offset < length:
        if offset + 16 > length:
            raise GlbError("GLB chunk header out of bounds")
        chunk_type, encoding, chunk_len = struct.unpack_from("<IIQ", data, offset)
        if chunk_len & _MSB64:
            raise GlbError("GLB chunkLength has its most significant bit set")
        start = offset + 16
        end = start + chunk_len
        if end > length:
            raise GlbError("GLB chunk out of bounds")
        chunks.append(GlbChunk(chunk_type, data[start:end], encoding))
        offset = min(-(-end // 8) * 8, length)  # skip 0..7 alignment bytes (not read, may be any value)
    return GlbContainer(version=3, chunks=chunks)


def _parse_main_json(container: GlbContainer) -> None:
    for i, chunk in enumerate(container.chunks):
        if chunk.type != CHUNK_JSON:
            continue
        if container.version == 2 and i != 0:
            raise GlbError("GLBv2 JSON chunk must be the first chunk")
        if chunk.encoding != ENCODING_PLAIN:
            raise GlbError(
                f"GLB main JSON chunk has unknown chunk encoding 0x{chunk.encoding:X}; refusing to load"
            )
        container.json_chunk_index = i
        try:
            container.json = json.loads(chunk.data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise GlbError(f"GLB main JSON chunk is not valid JSON: {exc}") from exc
        return
    raise GlbError("GLB missing JSON chunk")


# --- writing --------------------------------------------------------------------


def write_glb(chunks: list[GlbChunk], version: int = 3) -> bytes:
    """Serialize ``chunks`` as a GLBv2 or GLBv3 byte string.

    GLBv2: chunk data is padded to 4 bytes (JSON with spaces, others with
    zeros -- the padding becomes part of ``chunkLength``, as v2 requires).
    GLBv3: chunk data is written as-is (any length); zero padding to the next
    8-byte boundary is inserted *between* chunks only and is not counted in
    ``chunkLength``.
    """
    if version == 2:
        return _write_v2(chunks)
    if version == 3:
        return _write_v3(chunks)
    raise GlbError(f"unsupported GLB container version {version}")


def _write_v2(chunks: list[GlbChunk]) -> bytes:
    if any(c.encoding != ENCODING_PLAIN for c in chunks):
        raise GlbError("GLBv2 cannot carry chunkEncoding != 0")
    if sum(c.type == CHUNK_JSON for c in chunks) != 1 or chunks[0].type != CHUNK_JSON:
        raise GlbError("GLBv2 requires exactly one JSON chunk, as the first chunk")
    if sum(c.type == CHUNK_BIN for c in chunks) > 1:
        raise GlbError("GLBv2 allows at most one BIN chunk")
    body = bytearray()
    for c in chunks:
        pad_byte = b" " if c.type == CHUNK_JSON else b"\x00"
        data = c.data + pad_byte * (-len(c.data) % 4)
        body += struct.pack("<II", len(data), c.type) + data
    total = 12 + len(body)
    if total >= 1 << 32:
        raise GlbError("GLBv2 is limited to 4 GiB; use GLBv3")
    return struct.pack("<III", GLB_MAGIC, 2, total) + bytes(body)


def _write_v3(chunks: list[GlbChunk]) -> bytes:
    if not any(c.type == CHUNK_JSON and c.encoding == ENCODING_PLAIN for c in chunks):
        raise GlbError("GLBv3 requires at least one plain JSON chunk")
    first_json = next(c for c in chunks if c.type == CHUNK_JSON)
    if first_json.encoding != ENCODING_PLAIN:
        raise GlbError("the main (first) JSON chunk must have plain encoding")
    body = bytearray()
    for i, c in enumerate(chunks):
        body += struct.pack("<IIQ", c.type, c.encoding, len(c.data)) + c.data
        if i != len(chunks) - 1:
            body += b"\x00" * (-(16 + len(body)) % 8)  # keep absolute offsets 8-aligned (header is 16 bytes)
    total = 16 + len(body)
    if total & _MSB64:
        raise GlbError("GLB too large")
    return struct.pack("<IIQ", GLB_MAGIC, 3, total) + bytes(body)


def json_chunk(doc: dict[str, Any]) -> GlbChunk:
    """A plain JSON chunk for ``doc`` (compact, UTF-8, ``ensure_ascii=False`` so unique IDs stay readable)."""
    return GlbChunk(CHUNK_JSON, json.dumps(doc, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


def bin_chunk(data: bytes) -> GlbChunk:
    return GlbChunk(CHUNK_BIN, bytes(data))
