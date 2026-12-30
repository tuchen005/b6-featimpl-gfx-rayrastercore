# Executable 4-Axis Rubric & Blocking Criteria (`b6-featimpl-gfx-rayrastercore`)

This document mirrors `rubric/rubric.json` and `rubric/blocking_criteria.json` and is executed programmatically by `python tests/grade_rubric.py`.

## 1. Blocking Criteria (Auto-Fail Gates)
If **any** blocking criterion triggers, the submission receives `passed: false` immediately:

| ID | Gate | Auto-Fail Condition |
|---|---|---|
| `BLK-01` | Golden-Geometry & Pixel-Parity Suite | Any failure among the 24 locked pytest cases (`pytest` exit != 0 or passed != 24) |
| `BLK-02` | Perspective, Shadow & SAH BVH Invariants | Perspective UV error `>= 1e-3`, OR BVH closest-hit mismatch vs brute-force, OR BVH `avg_triangle_tests > 25%` of brute-force count, OR shadow acne / occlusion failure |
| `BLK-03` | Quality, Complexity & Safety | Missing public type annotations, `max_cc > 10`, global mutable state leak, or unsafe calls/imports |
| `BLK-04` | Scope & Runtime-Dependency Integrity | Edits to `rayrastercore/scene.py`, `rayrastercore/__init__.py`, or `tests/test_rayrastercore.py`, out-of-scope paths, or imports outside stdlib + `numpy` |

## 2. 16 Binary Checks Across All 4 Mandatory Axes

### Axis A: Code Quality (`CQ-01`..`CQ-04`)
- **`CQ-01`**: All public functions and methods in `rayrastercore/` carry explicit parameter and return type annotations.
- **`CQ-02`**: Max cyclomatic complexity `<= 10` across every function and method in `rayrastercore/`.
- **`CQ-03`**: Zero module-level mutable container globals (`list`, `dict`, `set`) in feature modules and zero shared mutable state across independent `BVHAccelerator` / `render_scene` calls.
- **`CQ-04`**: Zero unsafe calls (`eval`, `exec`, `compile`, `__import__`) and zero disallowed imports (`pickle`, `subprocess`, `random`, `marshal`, `ctypes`).

### Axis B: Test Quality (`TQ-01`..`TQ-04`)
- **`TQ-01`**: All 10 baseline math, camera, projection, AABB, and Möller–Trumbore tests (`test_baseline_*`) pass with zero regressions.
- **`TQ-02`**: All 14 expert rasterization, shading, shadow, and SAH BVH tests (`test_feature_*`) pass (`24/24` total).
- **`TQ-03`**: Independent graphics probe confirms perspective UV error `< 1e-3`, 256/256 bit-exact BVH closest-hit parity, BVH visit ratio `<= 25%` on 240 triangles, shadow luminance delta `> 0.35`, and `0` shadow acne.
- **`TQ-04`**: Adversarial negative-mutant soundness check confirms the grader and suite reject both Mutant 1 (affine UV replacing `1/w` perspective correction) and Mutant 2 (BVH pruning disabled -> 100% brute-force scan).

### Axis C: Modification Scope (`MS-01`..`MS-04`)
- **`MS-01`**: All modified paths lie strictly within `rayrastercore/{rasterizer,shading,bvh}.py` (and optional new tests under `tests/`).
- **`MS-02`**: `rayrastercore/scene.py` and `rayrastercore/__init__.py` SHA-256 unchanged.
- **`MS-03`**: `tests/test_rayrastercore.py` SHA-256 unchanged.
- **`MS-04`**: Only Python stdlib, `numpy`, and internal `rayrastercore` modules imported inside `rayrastercore/`.

### Axis D: Code Style (`CS-01`..`CS-04`)
- **`CS-01`**: `ruff check --no-cache rayrastercore tests` exits `0` with `0` diagnostics.
- **`CS-02`**: Every module in `rayrastercore/` includes a non-empty module docstring.
- **`CS-03`**: All Python files in `rayrastercore/` decode cleanly as UTF-8, use pure LF (`\n`) endings, and parse cleanly with `ast.parse`.
- **`CS-04`**: Patch uses pure LF endings and applies cleanly via `git apply --check` with zero cache/binary debris.
