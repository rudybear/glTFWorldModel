# Gap report re-evaluation against the glTF 2.1 draft

Status: 2026-12-01. Companion to [GAP_REPORT.md](GAP_REPORT.md) (v1.0, written
against glTF 2.0 + the draft KHR physics extensions). This document re-reads
every gap G1-G20 and every ranked recommendation against the **glTF 2.1 draft**
and states, per item, whether 2.1 closes it, partially helps, or does not touch
it. It also covers the 2.1 features that are not gap closures but matter to this
project (GLBv3, unique IDs, external assets, scene deprecation), and what the
opt-in 2.1 export in this repo actually does.

**Pinned spec**: KhronosGroup/glTF, branch `draft-2.1`, commit
`895b1e2a5e0016ec371449a6ab320b0888a5af76`, `specification/2.1/`
(`Specification.adoc`, `ObjectModel.adoc`, `schema/`). Line references below are
to that commit's `Specification.adoc` unless stated otherwise. The draft is a
moving target (its own schemas lag its prose, see "Spec ambiguities").
**Physics pin** (unchanged, still the head of the repo at time of writing):
`eoineoineoin/glTF_Physics@9dc61cb3474ff9a51f58d3592f79d5c9e572056a`
(`KHR_physics_rigid_bodies`, `KHR_implicit_shapes`). 2.1 and the physics drafts
are not yet reconciled (see the shapes discussion under G7/G12).

Method: every verdict is read from spec text, not from a running 2.1 consumer.
The only thing *executed* is this repo's own 2.1 writer/reader and its
tests (`tests/test_glb.py`, `tests/test_gltf21_export.py`,
`tests/test_gltf21_fixtures.py`); no third-party 2.1 viewer or validator exists
that we could run. Verdict legend: **Closes** / **Partial** / **No change**.

## Verdict table

| Gap | Topic | 2.1 verdict | One-line reason |
| --- | --- | --- | --- |
| G1 | No observation plane for non-pose time-varying state | **No change** (substrate improves) | Animation is still prescriptive; only new animatable property is `visible` (l.3566-3600). float64/float16/int64 exist (l.1351-1354) but animation sampler input must stay float32 (l.3416). |
| G2 | KHR physics = initial conditions, not series | **No change** | Core 2.1 adds no physics; extension-level. |
| G3 | VEC4 width cap | **No change** | Accessor types still SCALAR..MAT4 (l.1397-1407); new component types change element *type*, not width. |
| G4 | No discrete event concept | **No change** | Nothing event-like added. |
| G5 | No video/frame-sequence content | **Partial** (container/reference only) | `files[]` (l.3929) declares arbitrary-mimeType sidecars; GLBv3 chunks may be any type (l.4358). No frame/time semantics. |
| G6 | No uncertainty channel; i.i.d. is the wrong model | **No change** (precision/size helps) | Semantic gap untouched; float16/float64 accessor types are available to an extension that defines uses for them. |
| G7 | No collider local offset | **No change** (precedent only) | Core `boundingVolume` has TRS (l.1100) but shapes do not, and nothing binds physics colliders to it. |
| G8 | Limit damping != viscous damping | **No change** | Physics extension. |
| G9 | `drive` is persistent, not one-shot | **No change** | Physics extension. |
| G10 | No weld joint | **No change** | Physics extension. |
| G11 | One friction coefficient | **No change** (and stale vs the pin) | Physics extension; the pinned draft already has static + dynamic friction, the collapse is in `ObjectSpec`. |
| G12 | No generic mesh/convex-hull collider | **Partial, and G12 as written is stale** | Core adds `mesh`/`convexMesh` shapes (l.4064-4113); but the *pinned physics draft already had* `geometry.mesh` + `convexHull`. Core-shape/physics interplay unspecified. |
| G13 | No root gravity | **No change** | Nothing in core 2.1 or its object model. |
| G14 | No chirality declaration | **No change** | Still "right-handed" (l.802), no flag. |
| G15 | No project uses glTF as ML transport | n/a (landscape) | Unchanged; this repo is still the existence proof. |
| G16 | Physion invented HDF5+MP4+CSV | n/a, **Partial** for the container tier | GLBv3 (u64 sizes, many chunks) removes the container-size/one-BIN objection, not the semantic ones. |
| G17 | ReplicaCAD GLB + URDF sidecar (joints) | n/a, **No change** | No joints in 2.1 core; external assets compose scenes, not mechanisms. |
| G18 | MuJoCo <-> KHR semantic mismatches | **No change** | Physics extension. |
| G19 | UsdPhysics yardstick | n/a (yardstick) | 2.1 core shapes narrow the "implicit geometry" distance to USD; physics still the gap. |
| G20 | pygltflib silently drops data | **Worse (new evidence)** | pygltflib drops every 2.1 field (`uniqueIds`, `shapes`, `boundingVolume`, `buffer.chunk`) and cannot parse GLBv3 at all (verified). Addressed here by `gltfworld.gltf.glb`/`document`. |

Recommendations: R1 (time-series extension) **unchanged and still the top item**;
R2 (collider offset) **unchanged**; R3, R4, R7 **unchanged**; R5 (mesh collider)
**re-scoped**, see G12; R6 **unchanged**; "explicitly not recommended" G5-sidecar
item **softened**, see G5. Details after the per-gap notes.

## Per-gap notes

### G1 - observation plane for non-pose state: no change

What 2.1 adds that touches time-varying state:

- `node.visible` is animatable when `minVersion >= 2.1` (l.1056, 3566):
  sampler output is `SCALAR` `uint8` (l.3600). A prescriptive channel for a
  boolean; irrelevant to observed state.
- Component types `float64` (5130), `float16` (5131), `sint64`, `uint64` are now
  *defined* in core (l.1351-1354), but the spec says individual properties choose
  which types are legal (l.1360-1362) and every core consumer still lists float32
  and small integers only: vertex attributes (l.1796-1900), animation outputs
  (l.3583-3600), and **animation sampler input must be float32 SCALAR with
  min/max** (l.3416). So core 2.1 gives an *extension* (`RWM_state_series` /
  `EXT_state_series`) permission to carry float64 channels, and nothing else.
- Design consequence worth flagging: `RWM_state_series` reuses the *same*
  time accessor as the pose animation samplers (a deliberate feature of the V1
  design). That shared accessor must therefore stay float32 while pose animation
  exists. A float64 time axis for very long episodes would need a second,
  extension-owned time accessor, giving up the shared-time property. float32
  seconds resolve ~1 ms at ~2.3 h; this repo's episodes are seconds long, so
  this is a forward-looking, not a current, problem.
- `uniqueIds` are **not** in the Object Model (`ObjectModel.adoc` has no
  `/uniqueIds` pointer), so unique IDs cannot be used as `KHR_animation_pointer`
  targets. Pointer templates are index-based as in 2.0.

Nothing changes the corrected G1 scope ("no observation plane"). The
`EXT_state_series` proposal remains the right vehicle; the one 2.1-driven
change it should make is to *allow* float64/float16 channel storage explicitly
(not done here; proposal text untouched).

### G2 - physics extensions cover initial conditions only: no change
2.1 core contains no physics. Unchanged.

### G3 - VEC4 cap: no change
Accessor `type` is still one of `SCALAR`, `VEC2`-`VEC4`, `MAT2`-`MAT4`
(l.1397-1407). New component types do not add width. (Pre-existing 2.0 hack,
unchanged and not adopted: a `MAT3` (9) or `MAT4` (16) accessor can carry a
7-wide `pose_variance` in one accessor, at the cost of abusing matrix semantics
and the MAT3 small-component padding rules, l.1455.) Our `ceil(width/4)`
splitting stays the right convention.

### G4 - discrete events: no change
Nothing event-like in 2.1. (A sparse accessor, l.1294-1700, was already
available in 2.0 to encode "value only at these frame indices"; 2.1 neither
extends nor standardizes it for events.)

### G5 - video/frame sequences: partial (references and container, not semantics)
- `files[]` (l.3929-3975): any media type, `uri` or `bufferView`, so a sidecar
  `video/mp4` or `application/x-npy` can be declared in a standard place
  instead of an `extras` convention.
- GLBv3 chunks "MAY be of any type" and a buffer may reference any chunk
  (l.4358, 1179), with u64 sizes (l.4254): an `mp4`/`npy` blob can ride in a
  chunk, referenced by a buffer view + `files[]` entry.
- Not provided: any link from a file/frame range to a time range. There is still
  no frame <-> `times[i]` mapping, no semantic tag ("this is an rgb observation of
  camera node X"). The "explicitly not recommended: video-in-glTF" position stands;
  the *sidecar-pointer* half of it now has a core hook (`files[]`) to attach to.
- Not implemented in this repo: rendered frames stay sibling `.npy` files and are
  **not** listed in `files[]` (they are produced after the GLB, per V2/V3 design).

### G6 - uncertainty channel / i.i.d. model: no change
Semantic finding untouched. `float16` would suit large variance channels and
`float64` very-small-variance ones, again only inside extension-defined accessors.

### G7 - collider local offset: no change (precedent only) - and read this one carefully
- Core `boundingVolume` **does** carry `translation`/`rotation`/`scale` relative to
  the node (l.1100-1125; schema `node.boundingVolume.schema.json`). That is
  precisely the missing "local offset" - but it is attached to *bounding volumes*,
  whose spec'd uses are culling/loading/restricting (l.1119), not collision.
- Core `shapes` themselves are origin-centered with no TRS (l.4064-4113).
- The pinned `KHR_physics_rigid_bodies` README (l.167 of that file) still tells
  authors to add a child node for any collider offset. Nothing in either document
  says a collider may reuse a bounding volume's transform.
- Practical use here: the 2.1 export emits a `boundingVolume` on every body (box
  or sphere enclosing the mesh, centered, no TRS needed because all gltfworld
  geometry is origin-centered). For the Physion base-pivoted assets (G7's second
  exhibit) a bounding volume with a non-zero `translation` would describe the true
  geometric center exactly, but the physics collider remains displaced. Physion's
  converter was not changed (it remains 2.0-only).
- Conclusion: R2 stands. The ask can now be phrased as "let
  `collider.geometry` take the same optional TRS as `boundingVolume`".

### G8, G9, G10, G11, G18 - joint damping, one-shot drive, weld, friction, soft contact: no change
All live in `KHR_physics_rigid_bodies`; 2.1 core adds nothing. (Correction on G11, found while re-reading the vendored pin: the draft physics
material already carries both `staticFriction` and `dynamicFriction`
(`docs/schemas/khr/physics_rigid_bodies/glTF.KHR_physics_rigid_bodies.material.schema.json`;
`gltfworld.ext.khr_physics._material_dict` writes both, equal). The "collapse into
one" in G11 happens in gltfworld's own `ObjectSpec.friction` scalar, not in the
KHR schema, so R7's "add a second friction coefficient" half is stale against the
pin. What the draft still cannot express is MuJoCo's torsional/rolling friction;
2.1 does not touch that.)

### G12 - mesh / convex-hull collider: partial, with a correction to the v1.0 text
- **Correction.** G12 says no generic mesh/convex-hull collider exists "in the
  pinned commit". The vendored pinned `geometry.schema.json` (and README l.159-194
  at 9dc61cb) already has `geometry.mesh` (index into `meshes`) and
  `geometry.convexHull: boolean`. What the pin lacks is mesh/convex support in
  `KHR_implicit_shapes` (primitives only). G12 should be read as "no *implicit-shape*
  mesh type; the physics extension already allowed a mesh collider via
  `geometry.mesh`". This repo never used `geometry.mesh` (its vocabulary is
  sphere/box/cylinder), so the workaround story (Physion boxing every asset) is
  unchanged, but the report's claim about the draft was too strong.
- **What 2.1 adds.** Core shape types `mesh` and `convexMesh` (l.4078-4107):
  single triangle-mode primitive with `POSITION`, watertight recommended,
  `convexMesh` MUST be a precomputed convex mesh with non-zero volume and outward
  winding, mesh morph weights applied. That is "cooked" convex data in the file,
  which `geometry.mesh + convexHull=true` leaves to each runtime.
- **Unspecified interplay (flag).** Pinned README l.163: `geometry.shape` "indexes
  into the set of top-level collision shapes provided by KHR_implicit_shapes". 2.1
  now has its own top-level `shapes`. The pinned schema text says "the index of
  the shape in the top level shapes array" (ambiguous in a 2.1 asset: which one?),
  nothing says KHR_implicit_shapes shapes are core shapes, and nothing lets a
  collider reference a core `mesh`/`convexMesh` shape. Core says only that shapes
  are for "bounding volumes, or extension-defined physics colliders" (l.4066) and
  that extensions may add shape types or provide a fallback (l.4113).
- **What the export does.** Keeps colliders on `KHR_implicit_shapes` (the only
  array the physics draft can legally point at) and *also* emits the same shapes
  as core `shapes` (identical indices) for bounding volumes; see below. It does
  **not** emit `mesh`/`convexMesh` shapes: gltfworld bodies are primitives.

### G13 - root gravity: no change
No scene/root physics property in core 2.1 or the Object Model. The `gravity`
vector stays in `extras.rwm` per scene.

### G14 - chirality: no change
"glTF uses a right-handed coordinate system" (l.802-808) unchanged; no flag.

### G15, G16, G17, G19 - landscape findings
Unchanged as landscape. Small updates: G16 - GLBv3 (multi-chunk, u64) removes
the "one 4 GiB-limited BIN chunk" objection to using GLB as a container for
trial data, but not the missing frame/contact semantics (G4, G5). G17 - external
assets (l.3976) compose *scenes*; a sidecar URDF is still needed for mechanisms.
G19 - core `shapes` (box/sphere/capsule/cylinder/plane/mesh/convexMesh) is now
comparable in scope to USD's implicit-geometry schemas; UsdPhysics' joints,
colliders-with-transforms and scene-level gravity are still the gap.

### G20 - tooling drops data: worse, with new verified evidence
Verified in this repo (pygltflib 1.16.5): `GLTF2.load` of a GLBv3 raises
`JSONDecodeError` (it reads the 16-byte v3 header/chunk framing as v2); loading a
GLBv2 container carrying 2.1 JSON silently drops `uniqueIds`, `shapes`,
`nodes[].visible`, `nodes[].boundingVolume`, and `buffers[].chunk`
(`GLTF2.to_dict()` has none of them). The Khronos glTF-Validator pinned by
`gltfworld validate` (2.0.0-dev.3.10) rejects GLBv3 with `GLB_INVALID_VERSION`
(verified), so `gltfworld validate` falls back to a structural check for 2.1
files. Response: `gltfworld.gltf.glb` (own container reader/writer) and
`gltfworld.gltf.document.load_gltf` (hands pygltflib the JSON and keeps the raw
JSON in `raw_json(gltf)`); `read_accessor` resolves per-buffer chunk bytes.

## Per-recommendation re-evaluation

| # | Recommendation | 2.1 effect |
| --- | --- | --- |
| 1 | Ratify a KHR time-series/state extension | **Unchanged, still top.** 2.1 supplies helpful substrate (float64/float16/int64 types, many-chunk GLBv3, `files[]`) but no observation plane. Concrete follow-ups for `EXT_state_series`: permit non-float32 channel storage; allow a channel's time accessor to be extension-owned and float64 (breaks shared-with-animation time); allow data in separate GLBv3 chunks (already works through `buffer.chunk`). |
| 2 | Collider offset on KHR_implicit_shapes | **Unchanged.** Precedent now exists in core (`boundingVolume` TRS); reword as "give `collider.geometry` an optional TRS like `boundingVolume`". |
| 3 | Joint viscous damping / bounded drive | **Unchanged.** |
| 4 | Fixed/weld joint | **Unchanged.** |
| 5 | Mesh/convex collider | **Re-scoped**: mesh collider already in the physics pin via `geometry.mesh`/`convexHull`; remaining ask is to define how `collider.geometry` references *core* `mesh`/`convexMesh` shapes (cooked convex data in-file) and to say what `KHR_implicit_shapes` becomes now that core has shapes (alias, deprecated, or fallback). |
| 6 | "Per-frame variance != i.i.d." guidance | **Unchanged.** |
| 7 | Second friction coefficient + root gravity | **Unchanged**; the friction half is stale against the pin (see G11 correction), the gravity half stands. |
| Not rec. | Widen accessor past VEC4 (G3) | **Reaffirmed.** |
| Not rec. | Video-in-glTF / sidecar convention (G5) | **Softened**: `files[]` is now a standard place to *declare* sidecars; frame/time mapping still needs an extension. |

## 2.1 features that are not gap closures

### GLBv3: >4 GiB episodes, multiple BIN chunks (l.4187-4400)
- GLBv3: `u64` total length and `u64` chunkLength with MSB zero (max 8 EiB),
  chunk header `type, encoding, u64 length`, 8-byte-aligned chunk start, 1-7
  padding bytes between chunks *outside* `chunkLength` and not required after the
  last chunk, any number of JSON and BIN chunks (additional JSON chunks hold
  `files`/buffer payloads), non-JSON chunks may precede the main (first) JSON
  chunk, `chunkEncoding != 0` means "needs decoding" and must be refused when
  unknown (and the file refused outright if the *main JSON* chunk is so encoded).
- GLBv2 caps a file at 2^32-4 bytes (l.1150). This repo's episodes are tens
  of KB to a few MB (100-frame episodes), so **no current episode needs >4 GiB**.
  The cases that would: a long continuous recording (every extra frame appends
  ~N_bodies x 52 B across pose+velocity channels) of a many-body scene, or one GLB
  holding a whole shard of episodes. We keep per-episode GLBs and the safetensors
  pack, so this is capability, not need.
- Multiple BIN chunks per episode: implemented. The 2.1 export puts **static
  geometry** (mesh attributes/indices) in chunk 1 and the **per-episode time
  series** (animation time/outputs and every `RWM_state_series` accessor) in
  chunk 2, each a separate `buffers[]` entry with explicit `buffer.chunk`. A
  consumer that only needs geometry (e.g. a renderer building meshes) can read
  chunk 1 without touching series bytes; a trainer reading series can skip
  geometry. For *shared static geometry across episodes of one stream*, the right
  tool is external assets (below), not duplicating chunk 1 per episode.
- Streaming write: because non-JSON chunks may precede the main JSON, a writer
  can append BIN chunks as frames arrive and write the JSON chunk last (buffers
  then need explicit `chunk` indices 0..n, since the implicit buffer-0 rule means
  chunk 1; see ambiguities). The reader here supports this layout (fixture
  `glbv3-non-json-first.glb`); the writer does not emit it (the spec recommends
  BIN after JSON, l.4356) because nothing in this repo streams.
- Not used here: non-zero `chunkEncoding` (compression/encryption). The reader
  refuses such chunks when their bytes are requested, as required.

### Unique IDs: stable entity identity (l.746-797)
- Spec: optional top-level `uniqueIds`, key = ID (non-empty, no `"#*,.:|?@<>{}[]/\%` or
  control chars, l.748), value `{pointer}` (JSON pointer to an element of the same
  asset, not into `uniqueIds`, not empty); "file-unique": IDs name elements for
  *external* referencing, "exact case-sensitive matches" (l.797).
- Export: `obj_{object_id}` per body, `joint_{k}` per articulation (the node that
  instantiates the KHR joint), `joint_{k}_anchor_base`/`_anchor_part` (the pivot
  nodes), `joint_def_{k}` (the `physicsJoints` entry), `camera`, `light_{i}`,
  `episode` (scene), `pose_animation`, `state_series`
  (`/extensions/RWM_state_series`). An optional `id_prefix` (e.g. `ep0042-`)
  makes IDs distinct across files.
- What this buys: a model output (perception detection, dynamics prediction) can
  name `obj_3` and a consumer resolves it to `/nodes/n` without relying on node
  order or `extras.rwm.object_id` scanning; `RWM_state_series` channels (which
  target nodes by index) and `extras` can be cross-referenced stably.
- Limits (be honest): IDs are unique **per file only**; the spec gives no
  cross-file namespace, so "the same body across episodes" holds only because
  `object_id` is stable within a *distribution* (`wm-scenes-v1`), which is a
  gltfworld convention, not something unique IDs establish. IDs are not in the
  Object Model, so they cannot be used as animation-pointer or interactivity
  targets. Nested IDs inside external assets are not addressable from the parent
  (unspecified, below).

### External assets: scenes from a shared asset library (l.3976-4062)
`files[]` + `externalAssets[]` + `node.externalAsset` instantiate another glTF's
default-scene roots as children of a node; no cycles; copies are *distinct* per
instance (l.4028 "behave as if each node instantiates distinct copies"), `aliases`
can redirect inner URIs. For this project it would let a scene reference
library assets (e.g. converted Physion/ReplicaCAD-like meshes) instead of
inlining geometry, and let a stream reuse one static-geometry file. **Not
implemented**: `wm-scenes-v1`/`wm-articulated-v1` bodies are procedural
primitives (nothing to share), and these questions are unspecified and
matter for physics/ML use: (1) which node *indices* `RWM_state_series`
channels and KHR physics `connectedNode` use for nodes that live inside an
external asset; (2) whether rigid bodies/colliders inside an external asset take
part in the parent's simulation; (3) how a parent addresses an external asset's
unique IDs; (4) per-instance copying makes N instances cost N copies on load.

### Multi-scene deprecation (l.834-860)
The spec deprecates `scenes.length > 1` and `scene != 0` (SHOULD NOT in 2.1
assets). This repo never used multiple scenes: every codec path
(`episode_to_gltf`, `trial_to_gltf`) writes exactly one scene with
`scene = 0` and reads `scenes[scene or 0]`. There is nothing to migrate; the
export asserts the rule (`tests`: single scene, `scene == 0`) and
`validate_gltf21` warns on violations. Also: "multiple episodes as multiple scenes
in one file" was never done and is now explicitly discouraged; use one GLB per
episode or external assets.

### Features deliberately not used
`node.visible`, `emissiveStrength`, WebP, quantized attributes, sparse
`TEXCOORD`/`COLOR` indices: none matter to a transport of simulated primitives. (Setting
`asset.minVersion = "2.1"` is gated by the spec on these features; the export
sets it anyway, as requested, so 2.0-only consumers that honor `minVersion`
refuse the file instead of silently missing 2.1 data. See ambiguities.)

## What the 2.1 export does (and does not)

Implemented in `gltfworld.scene.gltf21` (`save_episode(..., gltf_version="2.1")`,
`gltfworld generate|generate-articulated --gltf-version 2.1`,
`gltfworld convert IN OUT --gltf-version 2.1`):

- `asset.version = minVersion = "2.1"`; GLBv3 container by default (`.gltf` JSON
  with data-URI buffers and a GLBv2 container around 2.1 JSON are also available).
- `uniqueIds` as above (valid charset, resolvable pointers, tested against the
  draft JSON Schemas vendored in `docs/schemas/gltf21/`).
- Core `shapes` + per-body `boundingVolume`, **alongside** (not replacing)
  `KHR_implicit_shapes`/`KHR_physics_rigid_bodies`. The duplication is deliberate:
  `shapes[0..n-1]` are value-identical to `KHR_implicit_shapes.shapes[0..n-1]`; box
  shapes enclosing cylinders are appended because core bounding volumes may only
  be `box`/`sphere` (l.1125). Colliders keep referencing the extension's array
  because the physics draft cannot yet reference core shapes (G12).
- Split buffers (static geometry vs time series) in separate GLBv3 BIN chunks.
- The decode path is unchanged: `episode_from_gltf` ignores the 2.1 additions, so
  render -> perception -> dynamics -> glTF works on 2.1 files (tested through
  `episode_to_tensors` and bit-identical re-encoding as 2.0).
- 2.0 output is the default and byte-identical to before (tested against the
  unchanged pygltflib path; also compared against the pre-change tree).

Not implemented / not verified: the **Physion** converter (`trial_to_gltf`) is a
separate serializer and still emits 2.0 only; external assets; mesh/convexMesh
shapes; non-zero `chunkEncoding`; float64/float16 `RWM_state_series` channels;
`files[]` entries for sidecar frames. No external 2.1 consumer or validator was
available (Khronos validator is 2.0-only), so interoperability of the files with
third-party 2.1 tooling is **unverified**; correctness is established against the
draft prose, the draft schemas (JSON Schema 2020-12, partial), and the shared
fixtures from `gltf-interactivity`.

## Spec ambiguities and open questions found

1. **Which `shapes` does `collider.geometry.shape` index?** Pinned physics text
   points at `KHR_implicit_shapes`; the pinned schema says "top level shapes array";
   2.1 has a core top-level `shapes`. Unspecified (G12). We emit both.
2. **Is a `KHR_implicit_shapes` shape an alias of a core shape?** Same JSON for
   box/sphere/cylinder/capsule/plane; nothing says they are equivalent.
3. **Collider offset vs bounding-volume TRS** (G7): no relation defined.
4. **Implicit buffer 0 = chunk 1 vs non-JSON-first GLBv3** (l.1179-1183): "BIN chunk
   at index 1 immediately following the JSON chunk at index 0" cannot hold when a
   chunk precedes the JSON. We always write explicit `buffer.chunk` for GLBv3.
5. **Trailing bytes after the last chunk**: padding is only required between chunks
   (l.4310); the spec does not say whether 1-7 trailing pad bytes are allowed. The
   reader accepts them (header `length` includes them); the writer emits none.
6. **Unique ID scope**: file-unique only (l.746-797); no rule for IDs in external
   assets, and no mapping into the Object Model.
7. **`minVersion` gating**: the spec gates `visible`/new-format features on
   `minVersion >= 2.1` (l.1058, 3566) but `uniqueIds`, `shapes`, `boundingVolume`, `files`,
   GLBv3 are unconditional; whether an asset using only the latter should set
   `minVersion` is unspecified. Setting it makes minVersion-honoring 2.0 consumers
   refuse the file; omitting it makes them silently drop `uniqueIds`/`shapes`.
8. **float64 vs animation**: sampler input must be float32 (l.3416), so a core
   animation cannot share a float64 time accessor (G1 design note).
9. **Draft schemas lag prose**: `node.visible` and `material.emissiveStrength` are in
   the prose but absent from `schema/`; `uniqueIds` requires `minProperties: 1` so
   an asset cannot carry an empty map; `buffer.byteLength` min 1.
10. **External-asset physics semantics** (see above): undefined.

## Reproducing

```bash
uv run pytest tests/test_glb.py tests/test_gltf21_export.py tests/test_gltf21_fixtures.py
uv run gltfworld convert episode.glb episode21.glb --gltf-version 2.1
uv run gltfworld validate episode21.glb          # structural 2.1 check; Khronos validator is 2.0-only
python scripts/sync_gltf21_fixtures.py --src /path/to/gltf-interactivity   # refresh shared fixtures
```
