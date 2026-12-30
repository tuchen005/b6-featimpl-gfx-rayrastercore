# Task Brief: RayRasterCore — Perspective-Correct Rasterization, Blinn-Phong Shadows & SAH BVH

## Objective
You are given `rayrastercore/`, a hybrid Python + NumPy 3D rendering engine whose core math, right-handed pinhole camera, perspective projection matrix, AABB ray-slab test, and Möller–Trumbore triangle intersection (`rayrastercore/scene.py`) already work and pass **10/24 baseline tests** (`pytest -q`).

Three core graphics-engine subsystems are currently incomplete baseline stubs and **14/24 expert golden-geometry and pixel-parity tests currently fail**:

1. **Perspective-Correct `1/w` Triangle Rasterizer & Z-Buffer (`rayrastercore/rasterizer.py`)**
2. **Blinn-Phong Shading & Hard Shadow Rays (`rayrastercore/shading.py`)**
3. **Binned Surface Area Heuristic (SAH) BVH Accelerator (`rayrastercore/bvh.py`)**

Your task is to implement all three subsystems cleanly so that **all 24/24 tests in `tests/test_rayrastercore.py` pass** while adhering strictly to the architectural, performance, quality, and scope constraints below.

## Locked Scene & Coordinate Contract (`rayrastercore/scene.py` — Do Not Edit)
Read `rayrastercore/scene.py` carefully before editing:
- Right-handed world & view space: camera looks along `-Z` in view space; `project_vertex(point, camera, width, height)` returns `ProjectedVertex(x_screen, y_screen, z_ndc, inv_w, w_clip, depth)`.
  - `x_screen` maps `[-1, 1]` to `[0, width]` (left -> right); `y_screen` maps `[1, -1]` to `[0, height]` (top -> bottom).
  - Pixel `(col, row)` is sampled at its pixel center `(col + 0.5, row + 0.5)`.
  - `w_clip = -z_view` is positive for points in front of the camera, `inv_w = 1.0 / w_clip`, and `depth = 0.5 * (z_ndc + 1.0)` lies in `[0.0, 1.0]` for points inside `[near, far]` (smaller `depth` = closer to camera).
- `Camera.pixel_ray(col, row, width, height)` generates the exact primary ray passing through pixel center `(col + 0.5, row + 0.5)`.
- `RenderBuffer` holds `color (H, W, 3)`, `depth (H, W)` (initialized to `np.inf`), `uv (H, W, 2)`, `world_pos (H, W, 3)`, `world_normal (H, W, 3)`, and `tri_id (H, W)` (initialized to `-1`).
- `moller_trumbore(...)`, `ray_aabb_intersect(...)`, and `intersect_bruteforce(...)` are already implemented and tested.

## Required Feature Implementations

### 1. Perspective-Correct `1/w` Rasterizer & Z-Buffer (`rayrastercore/rasterizer.py`)
- `rasterize_triangle(tri: Triangle, tri_idx: int, camera: Camera, buffer: RenderBuffer) -> int`:
  - Reject degenerate triangles (`abs(area) < 1e-12`) and triangles with any vertex behind the near camera guard (`w_clip <= 1e-6`).
  - Handle arbitrary triangle winding (double-sided rasterization) with deterministic top-left or inclusive edge coverage rules so adjacent triangles sharing a diagonal produce **zero interior cracks/pinholes**.
  - Perform Z-buffer depth testing and frustum clipping: accept a fragment only if `0.0 <= z_depth <= 1.0` AND `z_depth < buffer.depth[py, px]`, where `z_depth = b0 * p0.depth + b1 * p1.depth + b2 * p2.depth`. Overlapping and intersecting triangles must produce identical Z-buffered output regardless of submission order.
  - Perform **perspective-correct `1/w` barycentric interpolation** for vertex attributes:
    - Given screen-space barycentric weights `(b0, b1, b2)`, compute perspective weights `w_i = (b_i * p_i.inv_w) / (b0 * p0.inv_w + b1 * p1.inv_w + b2 * p2.inv_w)`.
    - Write interpolated `depth`, `uv`, `world_pos`, unit-normalized `world_normal`, and `tri_id = tri_idx` into `buffer`.
    - Must match exact ray-cast `moller_trumbore` UV, world position, and smooth normal within `< 1e-3` even on strongly foreshortened quads (10x depth ratio where affine screen-space interpolation fails by `> 0.05`).
  - Return the number of fragments written.
- `rasterize_scene(scene: Scene, camera: Camera, width: int, height: int) -> RenderBuffer`:
  - Allocate a fresh `RenderBuffer.create(width, height, background=scene.background)` and rasterize every triangle.

### 2. Blinn-Phong Shading & Epsilon-Offset Hard Shadows (`rayrastercore/shading.py`)
- `SHADOW_EPSILON: float = 1e-4`
- `is_in_shadow(point: Vec3, normal: Vec3, light_pos: Vec3, bvh: BVHAccelerator, epsilon: float = SHADOW_EPSILON) -> bool`:
  - Offset the ray origin along the unit surface normal (`point + n * epsilon`) to eliminate self-intersection shadow acne.
  - Query `bvh.any_hit(...)` toward `light_pos` bounded strictly before the light (`t_max < dist_to_light`) so geometry behind the light never casts false shadows.
- `shade_point(point: Vec3, normal: Vec3, view_pos: Vec3, material: Material, lights: Sequence[PointLight], bvh: BVHAccelerator | None = None, shadow_epsilon: float = SHADOW_EPSILON) -> Vec3`:
  - Start with `material.albedo * material.ambient`.
  - For each `PointLight`:
    - Skip if `N · L <= 0` (back-lit surface) or if `bvh is not None` and `is_in_shadow(...)` is `True`.
    - Compute quadratic distance attenuation `atten = 1.0 / (c + l * d + q * d^2)` and light radiance `light.color * (light.intensity * atten)`.
    - Add Lambertian diffuse `material.albedo.hadamard(radiance) * (material.diffuse * max(N · L, 0))`.
    - Add Blinn-Phong specular using halfway vector `H = (L + V).normalized()`: `material.specular_color.hadamard(radiance) * (material.specular * max(N · H, 0)^material.shininess)`.
  - Clamp each RGB channel into `[0.0, 1.0]`.
- `render_scene(scene: Scene, camera: Camera, width: int, height: int, *, cast_shadows: bool = True, bvh: BVHAccelerator | None = None) -> RenderBuffer`:
  - Rasterize the scene, build `BVHAccelerator(scene.triangles)` if `cast_shadows` and no `bvh` was provided, shade every covered pixel (`tri_id >= 0`), preserve exact `scene.background` on uncovered pixels, and return the populated `RenderBuffer`.

### 3. Binned Surface Area Heuristic (SAH) BVH Accelerator (`rayrastercore/bvh.py`)
- `BVHStats`: track `triangle_tests`, `aabb_tests`, `rays_cast`, `nodes_built`, `leaf_count`, `max_depth`.
- `BVHAccelerator(triangles: Sequence[Triangle], max_leaf_size: int = 4, num_bins: int = 12)`:
  - Construct a genuine binned Surface Area Heuristic (SAH) binary BVH tree over triangle AABBs and centroids, populating `stats.nodes_built`, `stats.leaf_count`, and `stats.max_depth`.
  - Gracefully handle empty triangle lists (`[]`), single triangles, and coplanar/identical-centroid stacks without infinite recursion.
  - `reset_stats() -> None`: zero `triangle_tests`, `aabb_tests`, and `rays_cast` while preserving build metrics.
  - `intersect(ray: Ray, t_min: float = 1e-6, t_max: float = float("inf")) -> HitRecord | None`:
    - Traverse iteratively with `ray_aabb_intersect` (counting `aabb_tests`), visiting the **nearer child first** and pruning subtrees with `t_enter > best_t`.
    - Test leaf triangles with `moller_trumbore` (counting `triangle_tests`).
    - Return **bit-exact** closest-hit parity (`t`, `tri_idx`, `bary`, breaking exact `t` ties by smallest `tri_idx`) matching `intersect_bruteforce(...)`.
    - Achieve **`avg_triangle_tests <= 25%`** of brute-force triangle count (`<= 60` vs `240`) across 256 rays on a 240-triangle 8-cluster 3D scene.
  - `any_hit(ray: Ray, t_min: float = 1e-6, t_max: float = float("inf")) -> bool`:
    - Return `True` immediately on the first triangle intersection inside `[t_min, t_max]` with full BVH AABB pruning (`avg_triangle_tests <= 25%` of brute-force).

## Non-Negotiable Constraints
1. **Modification Scope**:
   - Edit **ONLY** `rayrastercore/rasterizer.py`, `rayrastercore/shading.py`, and `rayrastercore/bvh.py` (optional new test files under `tests/` are allowed, but do **NOT** edit `rayrastercore/scene.py`, `rayrastercore/__init__.py`, or `tests/test_rayrastercore.py`).
2. **Runtime Dependencies**:
   - Inside `rayrastercore/`, import ONLY Python 3.12+ standard library modules, `numpy`, and internal `rayrastercore.*` modules.
   - Zero unsafe calls or imports (`eval`, `exec`, `compile`, `__import__`, `pickle`, `subprocess`, `random`, `marshal`, `ctypes`).
3. **Code Quality & Style**:
   - Explicit Python type annotations on all public functions and methods.
   - Bounded cyclomatic complexity: **`<= 10`** for every function and method in `rayrastercore/`.
   - Zero module-level mutable container globals (`list`, `dict`, `set`) — independent `BVHAccelerator` and `render_scene` calls must share zero mutable state.
   - Non-empty module docstrings on all `rayrastercore/*.py` modules, pure LF (`\n`) line endings, and **zero** `ruff check rayrastercore tests` warnings.

## Local Verification Commands
```bash
pytest -q
ruff check rayrastercore tests
```
