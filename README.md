# RayRasterCore — B6 Graphics Rendering Engine Feature Implementation Benchmark (`#22808`)

> **ClawHunt Order `#22808`** · Category: **B6 Feature Implementation · 图形渲染引擎 · 专家 · #13795**

## 1. Overview
This Harbor-structured repository delivers a complete, 100% original, offline-reproducible expert benchmark task for **3D graphics rendering engine feature engineering**:

- **Domain**: Hybrid Python + NumPy 3D Rendering Engine (`rayrastercore/`, runtime dependency `numpy` only) featuring a locked deterministic math/camera/projection/AABB/Möller–Trumbore baseline (`rayrastercore/scene.py`) and three core rendering subsystems to implement:
  1. **Perspective-Correct `1/w` Triangle Rasterizer & Z-Buffer (`rayrastercore/rasterizer.py`)**: Behind-camera/frustum clipping, deterministic top-left/inclusive edge rasterization with zero diagonal cracks, Z-buffer occlusion keeping nearest depth regardless of submission order (including intersecting triangles), and `1/w` perspective-correct UV, world-position, and unit world-normal interpolation (`< 1e-3` error vs exact ray-cast oracle).
  2. **Blinn-Phong Shading & Hard Shadow Rays (`rayrastercore/shading.py`)**: Physically consistent Blinn-Phong illumination (`ambient + diffuse * max(N·L, 0) + specular * max(N·H, 0)^shininess`) with quadratic distance attenuation, epsilon-offset (`1e-4 * N`) hard shadow visibility via BVH `any_hit` (zero shadow acne), and full integrated `render_scene()` pipeline.
  3. **Binned SAH BVH Ray-Tracing Accelerator (`rayrastercore/bvh.py`)**: Binned Surface Area Heuristic (SAH) binary tree construction (handling empty, single-triangle, and coplanar degenerate inputs cleanly), iterative ray-AABB slab traversal with nearest-child-first ordering and `t_enter > best_t` pruning, bit-exact closest-hit parity (`t`, `tri_idx`, `bary`) against brute-force, `avg_triangle_tests <= 25%` of brute-force triangle count, and early-exit `any_hit` shadow queries.
- **Reference Solution Results**:
  - **Baseline (`environment/repo/`)**: `10 passed, 14 failed` (`BLK-01`, `BLK-02` FAIL)
  - **Reference Patch (`solution/reference.patch`)**: **`24/24` pytest PASS**, SAH BVH **`1.30%` brute-force triangle visits** (`3.11 / 240` avg tests across 256 rays, `<= 25%` gate), perspective UV max error `< 1e-6` (vs `> 0.47` affine error), `ruff` 0 warnings, `max_cc <= 10`, **`16/16` 4-axis Rubric PASS**, **`0` Blocking Violations**, **`2/2` adversarial mutants rejected**.

## 2. Harbor Directory Layout

```text
b6-featimpl-gfx-rayrastercore/
├── README.md                          # Overview & clean-room verification commands
├── instruction.md                     # Self-contained expert feature implementation brief
├── task.toml                          # Harbor task manifest
├── LICENSE                            # MIT License
├── PROVENANCE_AND_LICENSE.md          # Full provenance & AI training/modification grant
├── .gitignore                         # Clean cache ignore rules
├── metadata.json                      # Machine-readable manifest & SHA-256 hashes
├── verification_report.json           # Generated 16/16 PASS grading report
├── environment/
│   ├── Dockerfile                     # Harbor Python 3.12-slim container spec
│   ├── requirements-lock.txt          # Pinned deps (numpy==2.4.4, pytest==9.2.0, ruff==0.17.8)
│   ├── setup_venv.py                  # Offline environment verification helper
│   └── repo/                          # Baseline repository (10 pass / 14 fail)
│       ├── pyproject.toml             # Pytest pythonpath configuration
│       ├── rayrastercore/             # __init__.py, scene.py (locked), rasterizer/shading/bvh
│       └── tests/test_rayrastercore.py # 24 locked golden-geometry & pixel-parity tests
├── solution/
│   ├── solve.sh                       # Standard Harbor patch application script
│   └── reference.patch                # Minimal pure-LF unified diff (3 feature modules only)
├── rubric/
│   ├── rubric.json                    # 16 executable binary checks across all 4 axes
│   ├── blocking_criteria.json         # 4 strict auto-fail blocking gates
│   └── RUBRIC.md                      # Human-readable rubric & blocking specification
└── tests/
    ├── test.sh                        # Harbor verifier entrypoint
    ├── check_package.py               # AC1: Harbor structure, schemas & git apply --check
    ├── grade_rubric.py                # AC2: 4-axis Rubric + Blocking + 2-mutant grader
    ├── verify_trial_artifact.py       # AC3: Independently reproduces blind model trial score
    ├── check_license.py               # AC4: License allowlist, grant clauses & 0 secret hits
    └── build_metadata.py              # Generates metadata.json SHA-256 manifest
```

## 3. Clean-Room Offline Verification Commands

Requires only **Python 3.12+** with `numpy==2.4.4`, `pytest==9.2.0`, and `ruff==0.17.8` (`pip install -r environment/requirements-lock.txt`); runs **100% offline**:

```bash
# Environment check
python environment/setup_venv.py

# AC1: Package completeness, Harbor layout, rubric schemas & git apply --check
python tests/check_package.py --allow-pending-trial

# AC2 (negative): Confirm unpatched baseline passes 10 math tests, fails 14 feature tests & triggers blocking gates
python tests/grade_rubric.py --target=baseline --expect-fail

# AC2 (positive): Grade reference patch across all 4 axes (16/16 PASS, 0 blocking, 2/2 mutants caught)
python tests/grade_rubric.py --target=solution --output=verification_report.json

# AC2 (patch mode): Verify direct patch application path used by blind-trial verifier
python tests/grade_rubric.py --target=patch --patch-file=solution/reference.patch --skip-mutants

# AC4: Audit provenance, MIT + AI training/modification grant, dep licenses & 0 secret hits
python tests/check_license.py
```
