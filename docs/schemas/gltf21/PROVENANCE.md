# Provenance

JSON Schema files in this directory are vendored, unmodified, from the glTF 2.1
draft:

- **Repo**: https://github.com/KhronosGroup/glTF
- **Branch**: `draft-2.1`
- **Pinned commit**: `895b1e2a5e0016ec371449a6ab320b0888a5af76`
- **Source path**: `specification/2.1/schema/*.json`
- **Vendored on**: 2026-12-01

These are DRAFT schemas (JSON Schema 2020-12). They are known to be incomplete
relative to the draft prose: e.g. `node.visible` and `material.emissiveStrength`
are described in `Specification.adoc` but are not in the schemas at this commit.
Used by `tests/test_gltf21_export.py` to validate the structure of 2.1 episodes.
