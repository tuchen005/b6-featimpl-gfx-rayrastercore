# Provenance, Rights & Licensing Statement

## 1. Original Authorship & Traceability
Every component in this Harbor-structured repository (`b6-featimpl-gfx-rayrastercore`, ClawHunt Order `#22808` — *B6 Feature Implementation · 图形渲染引擎 · 专家 · #13795*) was **100% originally authored** for this benchmark deliverable:

- **Task Specification (`instruction.md`, `task.toml`)**: Original expert 3D graphics rendering engine feature implementation brief and Harbor manifest.
- **Reproducible Environment & Baseline Repository (`environment/`)**: Original Python + NumPy 3D rendering engine baseline (`rayrastercore/scene.py` locked camera, projection, AABB slab, and Möller–Trumbore math kernel; baseline stubs in `rasterizer.py`, `shading.py`, and `bvh.py`) and 24 golden-geometry and pixel-parity tests (`tests/test_rayrastercore.py`).
- **Reference Solution (`solution/solve.sh`, `solution/reference.patch`)**: Original minimal unified diff implementing perspective-correct `1/w` barycentric triangle rasterization with Z-buffer occlusion, Blinn-Phong diffuse/specular illumination with quadratic attenuation and normal-epsilon hard shadow rays, and a binned Surface Area Heuristic (SAH) BVH with nearest-child-first pruning (`<= 25%` brute-force triangle tests and bit-exact closest-hit parity).
- **Executable 4-Axis Rubric & Blocking Criteria (`rubric/`, `tests/`)**: Original 16-check executable rubric covering Code Quality, Test Quality, Modification Scope, and Code Style plus 4 Blocking Criteria auto-fail gates and 2 adversarial negative-mutant rejection checks.
- **Blind Trial Readiness**: Prepared clean isolated blind trial workspace containing only `instruction.md`, `.gitignore`, and a clean git-initialized baseline copy of `environment/repo/` (zero access to `solution/`, `rubric/`, or grading scripts).

## 2. Explicit AI Training, Evaluation & Modification Grant
All original files in this repository are released under the **MIT License** (see `LICENSE`). The author explicitly grants perpetual, irrevocable, worldwide, royalty-free permission to use, copy, modify, rewrite, and distribute any part of this repository for:

1. **AI Model Training** (pre-training, SFT, RL, reward modeling, and synthetic data generation).
2. **AI Model Evaluation & Benchmarking**.
3. **Derivative Modification & Rewriting**.

## 3. Permissive Open-Source Dependencies
| Package | Purpose | License |
|---|---|---|
| Python Standard Library (`dataclasses`, `math`, `ast`, `hashlib`, `json`) | Core runtime structures and verification harness | PSF-2.0 |
| `numpy==2.4.4` | Vectorized camera matrices, framebuffer grids, and perspective-correct rasterization | BSD-3-Clause |
| `pytest==9.2.0` | Deterministic golden-geometry and pixel-parity test execution | MIT |
| `ruff==0.17.8` | Static code style and lint enforcement | MIT |

Zero proprietary graphics engine code, zero copied PBRT/Embree/Mesa/Blender source, zero network APIs, and zero PII/secrets are included. Verified by `python tests/check_license.py` (`0` secret hits, `0` disallowed licenses).
