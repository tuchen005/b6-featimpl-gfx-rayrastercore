"""Locked 24-test golden-geometry & pixel-parity verification suite for RayRasterCore.

Test breakdown:
- 10 baseline tests (test_baseline_01..10): verify locked scene/camera/projection/AABB/
  Moller-Trumbore primitives and PASS on the unpatched baseline.
- 14 expert feature tests (test_feature_01..14): verify perspective-correct 1/w
  rasterization, Z-buffer occlusion, Blinn-Phong diffuse/specular + epsilon hard shadows,
  SAH BVH acceleration (<= 25% brute-force visits + bit-exact closest-hit parity), and
  full integrated render_scene invariants. FAIL on baseline; PASS after reference patch.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from rayrastercore import (
    AABB,
    BVHAccelerator,
    Camera,
    Material,
    PointLight,
    Ray,
    RenderBuffer,
    Scene,
    Triangle,
    Vec3,
    intersect_bruteforce,
    is_in_shadow,
    make_flat_triangle,
    moller_trumbore,
    project_vertex,
    rasterize_scene,
    rasterize_triangle,
    ray_aabb_intersect,
    render_scene,
    shade_point,
)


def _make_sphere_cluster(center: Vec3, radius: float, material_id: int = 0) -> list[Triangle]:
    """Build a watertight 30-triangle faceted sphere around center."""
    sectors = 5
    north = center + Vec3(0.0, radius, 0.0)
    south = center + Vec3(0.0, -radius, 0.0)
    y_lat = radius * 0.6
    r_lat = radius * 0.8

    upper: list[Vec3] = []
    equator: list[Vec3] = []
    lower: list[Vec3] = []
    for k in range(sectors):
        phi = 2.0 * math.pi * k / sectors
        cp = math.cos(phi)
        sp = math.sin(phi)
        upper.append(center + Vec3(r_lat * cp, y_lat, r_lat * sp))
        equator.append(center + Vec3(radius * cp, 0.0, radius * sp))
        lower.append(center + Vec3(r_lat * cp, -y_lat, r_lat * sp))

    tris: list[Triangle] = []
    for k in range(sectors):
        kn = (k + 1) % sectors
        tris.append(make_flat_triangle(north, upper[kn], upper[k], material_id=material_id))
        tris.append(make_flat_triangle(upper[k], upper[kn], equator[kn], material_id=material_id))
        tris.append(make_flat_triangle(upper[k], equator[kn], equator[k], material_id=material_id))
        tris.append(make_flat_triangle(equator[k], equator[kn], lower[kn], material_id=material_id))
        tris.append(make_flat_triangle(equator[k], lower[kn], lower[k], material_id=material_id))
        tris.append(make_flat_triangle(south, lower[k], lower[kn], material_id=material_id))
    return tris


def _build_eight_cluster_scene() -> tuple[list[Triangle], list[Vec3]]:
    """Create a 240-triangle 3D scene with 8 octant-separated sphere clusters."""
    centers: list[Vec3] = []
    tris: list[Triangle] = []
    for idx in range(8):
        cx = -5.0 if (idx & 1) == 0 else 5.0
        cy = -5.0 if (idx & 2) == 0 else 5.0
        cz = -5.0 if (idx & 4) == 0 else 5.0
        c = Vec3(cx, cy, cz)
        centers.append(c)
        tris.extend(_make_sphere_cluster(c, radius=1.1, material_id=0))
    return tris, centers


def _build_256_probe_rays(centers: list[Vec3]) -> list[Ray]:
    """Generate 256 deterministic probe rays mixing cluster hits and empty-space misses."""
    origins = [
        Vec3(0.0, 0.0, 0.0),
        Vec3(0.2, -0.3, 14.0),
        Vec3(12.5, 2.5, 1.5),
        Vec3(-11.0, -3.0, 9.0),
    ]
    rays: list[Ray] = []
    # 192 rays aimed near the 8 cluster centers (24 rays per cluster across 4 origins)
    for c_idx, center in enumerate(centers):
        for r_idx in range(24):
            orig = origins[(c_idx + r_idx) % len(origins)]
            ang = 2.0 * math.pi * (r_idx / 24.0)
            rad = 0.2 + 0.75 * ((r_idx % 4) / 3.0)
            target = center + Vec3(rad * math.cos(ang), rad * math.sin(ang), 0.35 * math.sin(2.0 * ang))
            rays.append(Ray(origin=orig, direction=(target - orig).normalized()))
    # 64 rays sweeping across octant gaps and exterior directions
    for m_idx in range(64):
        orig = origins[m_idx % len(origins)]
        ang = 2.0 * math.pi * (m_idx / 64.0)
        elev = -0.35 + 0.70 * ((m_idx % 8) / 7.0)
        d = Vec3(math.cos(ang), elev, math.sin(ang)).normalized()
        rays.append(Ray(origin=orig, direction=d))
    return rays


# ---------------------------------------------------------------------------
# 10 Baseline Tests (PASS on baseline AND PASS on patched solution)
# ---------------------------------------------------------------------------


def test_baseline_01_vec3_algebra_and_normalization() -> None:
    a = Vec3(1.0, 2.0, 3.0)
    b = Vec3(4.0, -5.0, 6.0)
    assert a + b == Vec3(5.0, -3.0, 9.0)
    assert b - a == Vec3(3.0, -7.0, 3.0)
    assert a.dot(b) == pytest.approx(12.0)
    c = Vec3(1.0, 0.0, 0.0).cross(Vec3(0.0, 1.0, 0.0))
    assert c == Vec3(0.0, 0.0, 1.0)
    assert a.hadamard(b) == Vec3(4.0, -10.0, 18.0)
    assert Vec3(3.0, 4.0, 0.0).length() == pytest.approx(5.0)
    n = Vec3(3.0, 4.0, 0.0).normalized()
    assert n.length() == pytest.approx(1.0)
    assert Vec3(0.0, 0.0, 0.0).normalized() == Vec3(0.0, 0.0, 0.0)
    assert Vec3.from_array(a.to_array()) == a


def test_baseline_02_aabb_bounds_union_and_surface_area() -> None:
    empty = AABB.empty()
    assert empty.is_empty()
    assert empty.surface_area() == 0.0
    box_a = AABB.from_points([Vec3(0.0, 0.0, 0.0), Vec3(2.0, 3.0, 4.0)])
    assert box_a.surface_area() == pytest.approx(52.0)
    assert box_a.centroid() == Vec3(1.0, 1.5, 2.0)
    box_b = AABB(Vec3(-1.0, 1.0, 0.0), Vec3(1.0, 5.0, 2.0))
    merged = box_a.union(box_b)
    assert merged.min_pt == Vec3(-1.0, 0.0, 0.0)
    assert merged.max_pt == Vec3(2.0, 5.0, 4.0)
    assert empty.union(box_a) == box_a


def test_baseline_03_camera_view_and_projection_matrices() -> None:
    cam = Camera(
        position=Vec3(2.0, 3.0, 5.0),
        target=Vec3(0.0, 0.0, 0.0),
        up=Vec3(0.0, 1.0, 0.0),
        fov_y_deg=60.0,
        aspect=16.0 / 9.0,
        near=0.5,
        far=50.0,
    )
    vm = cam.view_matrix()
    rot = vm[:3, :3]
    assert np.allclose(rot @ rot.T, np.eye(3), atol=1e-12)
    origin_in_view = vm @ np.array([2.0, 3.0, 5.0, 1.0])
    assert np.allclose(origin_in_view[:3], np.zeros(3), atol=1e-12)

    pm = cam.projection_matrix()
    near_clip = pm @ np.array([0.0, 0.0, -cam.near, 1.0])
    far_clip = pm @ np.array([0.0, 0.0, -cam.far, 1.0])
    assert near_clip[2] / near_clip[3] == pytest.approx(-1.0, abs=1e-9)
    assert far_clip[2] / far_clip[3] == pytest.approx(1.0, abs=1e-9)


def test_baseline_04_project_vertex_screen_and_inv_w() -> None:
    cam = Camera(
        position=Vec3(0.0, 0.0, 0.0),
        target=Vec3(0.0, 0.0, -1.0),
        fov_y_deg=90.0,
        aspect=1.0,
        near=1.0,
        far=100.0,
    )
    p_near = project_vertex(Vec3(0.0, 0.0, -2.0), cam, width=100, height=100)
    p_far = project_vertex(Vec3(0.0, 0.0, -10.0), cam, width=100, height=100)
    assert p_near.x_screen == pytest.approx(50.0)
    assert p_near.y_screen == pytest.approx(50.0)
    assert p_near.w_clip == pytest.approx(2.0)
    assert p_near.inv_w == pytest.approx(0.5)
    assert p_far.inv_w == pytest.approx(0.1)
    assert 0.0 < p_near.depth < p_far.depth < 1.0

    p_top_left = project_vertex(Vec3(-2.0, 2.0, -2.0), cam, width=100, height=100)
    assert p_top_left.x_screen == pytest.approx(0.0)
    assert p_top_left.y_screen == pytest.approx(0.0)


def test_baseline_05_camera_pixel_ray_inverse_projection() -> None:
    cam = Camera(
        position=Vec3(1.5, 2.0, 4.0),
        target=Vec3(-0.5, 0.5, -2.0),
        fov_y_deg=55.0,
        aspect=1.25,
        near=0.2,
        far=80.0,
    )
    width, height = 80, 64
    for col, row in [(0, 0), (39, 31), (79, 63), (17, 45)]:
        ray = cam.pixel_ray(col, row, width, height)
        assert ray.direction.length() == pytest.approx(1.0, abs=1e-12)
        world_pt = ray.at(7.5)
        proj = project_vertex(world_pt, cam, width, height)
        assert proj.x_screen == pytest.approx(col + 0.5, abs=1e-6)
        assert proj.y_screen == pytest.approx(row + 0.5, abs=1e-6)


def test_baseline_06_ray_aabb_intersect_hits_and_misses() -> None:
    box = AABB(Vec3(-1.0, -1.0, -3.0), Vec3(1.0, 1.0, -1.0))
    hit, t0, t1 = ray_aabb_intersect(Ray(Vec3(0.0, 0.0, 2.0), Vec3(0.0, 0.0, -1.0)), box)
    assert hit is True
    assert t0 == pytest.approx(3.0)
    assert t1 == pytest.approx(5.0)

    miss, _, _ = ray_aabb_intersect(Ray(Vec3(2.5, 0.0, 2.0), Vec3(0.0, 0.0, -1.0)), box)
    assert miss is False

    inside, ti0, ti1 = ray_aabb_intersect(Ray(Vec3(0.0, 0.0, -2.0), Vec3(1.0, 0.0, 0.0)), box)
    assert inside is True
    assert ti0 == pytest.approx(1e-6)
    assert ti1 == pytest.approx(1.0)


def test_baseline_07_moller_trumbore_hit_barycentric_and_interpolation() -> None:
    tri = Triangle(
        v0=Vec3(0.0, 0.0, -4.0),
        v1=Vec3(2.0, 0.0, -4.0),
        v2=Vec3(0.0, 2.0, -4.0),
        n0=Vec3(0.0, 0.0, 1.0),
        n1=Vec3(0.0, 0.0, 1.0),
        n2=Vec3(0.0, 0.0, 1.0),
        uv0=(0.0, 0.0),
        uv1=(1.0, 0.0),
        uv2=(0.0, 1.0),
    )
    ray = Ray(Vec3(0.5, 0.5, 0.0), Vec3(0.0, 0.0, -1.0))
    hit = moller_trumbore(ray, tri, tri_idx=7)
    assert hit is not None
    assert hit.tri_idx == 7
    assert hit.t == pytest.approx(4.0)
    assert sum(hit.bary) == pytest.approx(1.0)
    assert hit.bary == pytest.approx((0.5, 0.25, 0.25))
    assert hit.uv == pytest.approx((0.25, 0.25))
    assert hit.point == Vec3(0.5, 0.5, -4.0)


def test_baseline_08_moller_trumbore_miss_and_t_bounds() -> None:
    tri = make_flat_triangle(Vec3(0.0, 0.0, -3.0), Vec3(1.0, 0.0, -3.0), Vec3(0.0, 1.0, -3.0))
    assert moller_trumbore(Ray(Vec3(0.8, 0.8, 0.0), Vec3(0.0, 0.0, -1.0)), tri) is None
    assert moller_trumbore(Ray(Vec3(0.2, 0.2, 0.0), Vec3(1.0, 0.0, 0.0)), tri) is None
    assert moller_trumbore(Ray(Vec3(0.2, 0.2, 0.0), Vec3(0.0, 0.0, 1.0)), tri) is None
    assert moller_trumbore(Ray(Vec3(0.2, 0.2, 0.0), Vec3(0.0, 0.0, -1.0)), tri, t_max=2.5) is None
    back_hit = moller_trumbore(Ray(Vec3(0.2, 0.2, -5.0), Vec3(0.0, 0.0, 1.0)), tri)
    assert back_hit is not None
    assert back_hit.t == pytest.approx(2.0)


def test_baseline_09_bruteforce_closest_hit_ordering() -> None:
    tri_far = make_flat_triangle(Vec3(-1.0, -1.0, -6.0), Vec3(1.0, -1.0, -6.0), Vec3(0.0, 1.0, -6.0))
    tri_near = make_flat_triangle(Vec3(-1.0, -1.0, -2.5), Vec3(1.0, -1.0, -2.5), Vec3(0.0, 1.0, -2.5))
    ray = Ray(Vec3(0.0, 0.0, 0.0), Vec3(0.0, 0.0, -1.0))
    h1 = intersect_bruteforce([tri_far, tri_near], ray)
    h2 = intersect_bruteforce([tri_near, tri_far], ray)
    assert h1 is not None and h2 is not None
    assert h1.t == pytest.approx(2.5)
    assert h2.t == pytest.approx(2.5)
    assert h1.tri_idx == 1 and h2.tri_idx == 0


def test_baseline_10_render_buffer_initialization_and_scene_helpers() -> None:
    bg = Vec3(0.1, 0.2, 0.3)
    buf = RenderBuffer.create(width=16, height=12, background=bg)
    assert buf.color.shape == (12, 16, 3)
    assert buf.depth.shape == (12, 16)
    assert np.all(np.isinf(buf.depth))
    assert np.all(buf.tri_id == -1)
    assert np.allclose(buf.color[5, 7], [0.1, 0.2, 0.3])
    tri = make_flat_triangle(Vec3(0.0, 0.0, 0.0), Vec3(2.0, 0.0, 0.0), Vec3(0.0, 2.0, 0.0))
    assert tri.geometric_normal() == Vec3(0.0, 0.0, 1.0)
    assert tri.centroid().x == pytest.approx(2.0 / 3.0)


# ---------------------------------------------------------------------------
# 14 Expert Feature Tests (FAIL on baseline; PASS after reference patch)
# ---------------------------------------------------------------------------


def test_feature_01_perspective_correct_uv_foreshortened_quad() -> None:
    cam = Camera(
        position=Vec3(0.0, 1.6, 0.0),
        target=Vec3(0.0, 0.0, -5.0),
        fov_y_deg=60.0,
        aspect=1.0,
        near=0.5,
        far=50.0,
    )
    v_bl = Vec3(-2.5, 0.0, -1.5)
    v_br = Vec3(2.5, 0.0, -1.5)
    v_tr = Vec3(2.5, 0.0, -15.0)
    v_tl = Vec3(-2.5, 0.0, -15.0)
    up = Vec3(0.0, 1.0, 0.0)
    t0 = Triangle(v_bl, v_br, v_tr, up, up, up, (0.0, 0.0), (1.0, 0.0), (1.0, 1.0), 0)
    t1 = Triangle(v_bl, v_tr, v_tl, up, up, up, (0.0, 0.0), (1.0, 1.0), (0.0, 1.0), 0)
    scene = Scene(triangles=(t0, t1), materials=(Material(),))

    w, h = 64, 64
    buf = rasterize_scene(scene, cam, w, h)

    # Compute screen-space affine reference to guarantee this scene strongly separates 1/w vs affine
    proj_map = [
        (project_vertex(t.v0, cam, w, h), project_vertex(t.v1, cam, w, h), project_vertex(t.v2, cam, w, h))
        for t in (t0, t1)
    ]

    covered = 0
    max_persp_err = 0.0
    max_affine_err = 0.0
    for row in range(h):
        for col in range(w):
            tid = int(buf.tri_id[row, col])
            if tid < 0:
                continue
            ray = cam.pixel_ray(col, row, w, h)
            gt = intersect_bruteforce(scene.triangles, ray)
            if gt is None:
                continue
            covered += 1
            du = abs(float(buf.uv[row, col, 0]) - gt.uv[0])
            dv = abs(float(buf.uv[row, col, 1]) - gt.uv[1])
            max_persp_err = max(max_persp_err, du, dv)

            p0, p1, p2 = proj_map[tid]
            area = (p1.x_screen - p0.x_screen) * (p2.y_screen - p0.y_screen) - (
                p1.y_screen - p0.y_screen
            ) * (p2.x_screen - p0.x_screen)
            cx, cy = col + 0.5, row + 0.5
            b0 = ((p2.x_screen - p1.x_screen) * (cy - p1.y_screen) - (p2.y_screen - p1.y_screen) * (cx - p1.x_screen)) / area
            b1 = ((p0.x_screen - p2.x_screen) * (cy - p2.y_screen) - (p0.y_screen - p2.y_screen) * (cx - p2.x_screen)) / area
            b2 = 1.0 - b0 - b1
            affine_uv = scene.triangles[tid].interpolate_uv((b0, b1, b2))
            max_affine_err = max(max_affine_err, abs(affine_uv[0] - gt.uv[0]), abs(affine_uv[1] - gt.uv[1]))

    assert covered >= 200
    assert max_affine_err > 0.05
    assert max_persp_err < 1e-3


def test_feature_02_perspective_correct_world_pos_and_smooth_normal() -> None:
    cam = Camera(
        position=Vec3(0.0, 1.2, 0.0),
        target=Vec3(0.0, 0.0, -5.0),
        fov_y_deg=60.0,
        aspect=1.0,
        near=0.4,
        far=40.0,
    )
    tri = Triangle(
        v0=Vec3(-2.0, -0.5, -1.6),
        v1=Vec3(2.0, -0.5, -1.6),
        v2=Vec3(0.2, 1.5, -12.0),
        n0=Vec3(-0.4, 0.8, 0.4).normalized(),
        n1=Vec3(0.4, 0.8, 0.4).normalized(),
        n2=Vec3(0.0, 0.2, 0.98).normalized(),
        uv0=(0.0, 0.0),
        uv1=(1.0, 0.0),
        uv2=(0.5, 1.0),
    )
    buf = RenderBuffer.create(64, 64)
    written = rasterize_triangle(tri, 0, cam, buf)
    assert written >= 150

    max_pos_err = 0.0
    max_nrm_err = 0.0
    checked = 0
    for row in range(64):
        for col in range(64):
            if int(buf.tri_id[row, col]) != 0:
                continue
            gt = moller_trumbore(cam.pixel_ray(col, row, 64, 64), tri, tri_idx=0)
            if gt is None:
                continue
            checked += 1
            pos = Vec3.from_array(buf.world_pos[row, col])
            nrm = Vec3.from_array(buf.world_normal[row, col])
            assert nrm.length() == pytest.approx(1.0, abs=1e-5)
            max_pos_err = max(max_pos_err, (pos - gt.point).length())
            max_nrm_err = max(max_nrm_err, (nrm - gt.normal).length())

    assert checked >= 150
    assert max_pos_err < 1e-3
    assert max_nrm_err < 1e-3


def test_feature_03_zbuffer_occlusion_order_independent() -> None:
    cam = Camera(position=Vec3(0.0, 0.0, 0.0), target=Vec3(0.0, 0.0, -1.0), fov_y_deg=60.0)
    near_tri = make_flat_triangle(
        Vec3(-0.7, -0.7, -2.0), Vec3(0.7, -0.7, -2.0), Vec3(0.0, 0.7, -2.0), uv0=(0.1, 0.1), uv1=(0.9, 0.1), uv2=(0.5, 0.9)
    )
    far_tri = make_flat_triangle(
        Vec3(-2.0, -2.0, -5.0), Vec3(2.0, -2.0, -5.0), Vec3(0.0, 2.0, -5.0), uv0=(0.0, 0.0), uv1=(1.0, 0.0), uv2=(0.5, 1.0)
    )
    scene_nf = Scene(triangles=(near_tri, far_tri), materials=(Material(),))
    scene_fn = Scene(triangles=(far_tri, near_tri), materials=(Material(),))

    buf_nf = rasterize_scene(scene_nf, cam, 48, 48)
    buf_fn = rasterize_scene(scene_fn, cam, 48, 48)

    assert np.allclose(buf_nf.depth, buf_fn.depth, equal_nan=True)
    assert np.allclose(buf_nf.uv, buf_fn.uv, atol=1e-9)
    assert np.allclose(buf_nf.world_pos, buf_fn.world_pos, atol=1e-9)
    # Center pixel (24, 24) MUST belong to the near triangle in both submission orders
    assert int(buf_nf.tri_id[24, 24]) == 0
    assert int(buf_fn.tri_id[24, 24]) == 1
    assert buf_nf.world_pos[24, 24, 2] == pytest.approx(-2.0, abs=1e-3)


def test_feature_04_zbuffer_intersecting_triangles_exact_seam() -> None:
    cam = Camera(position=Vec3(0.0, 0.0, 0.0), target=Vec3(0.0, 0.0, -1.0), fov_y_deg=60.0)
    # Tri 0 is nearer on the left (x < 0) and farther on the right (x > 0)
    tri_a = make_flat_triangle(
        Vec3(-1.5, -1.2, -2.2),
        Vec3(1.5, -1.2, -5.8),
        Vec3(0.0, 1.4, -4.0),
    )
    # Tri 1 is farther on the left (x < 0) and nearer on the right (x > 0)
    tri_b = make_flat_triangle(
        Vec3(-1.5, -1.2, -5.8),
        Vec3(1.5, -1.2, -2.2),
        Vec3(0.0, 1.4, -4.0),
    )
    scene = Scene(triangles=(tri_a, tri_b), materials=(Material(),))
    buf = rasterize_scene(scene, cam, 64, 64)

    left_a = 0
    right_b = 0
    for row in range(64):
        for col in range(64):
            tid = int(buf.tri_id[row, col])
            if tid < 0:
                continue
            gt = intersect_bruteforce(scene.triangles, cam.pixel_ray(col, row, 64, 64))
            if gt is None:
                continue
            if col < 28 and gt.tri_idx == 0:
                assert tid == 0
                left_a += 1
            elif col > 35 and gt.tri_idx == 1:
                assert tid == 1
                right_b += 1
            assert (Vec3.from_array(buf.world_pos[row, col]) - gt.point).length() < 1e-3

    assert left_a >= 40
    assert right_b >= 40


def test_feature_05_rasterizer_shared_diagonal_no_cracks_and_frustum_clip() -> None:
    cam = Camera(position=Vec3(0.0, 0.0, 0.0), target=Vec3(0.0, 0.0, -1.0), fov_y_deg=90.0, near=0.5, far=10.0)
    # Full square at z=-2 projecting to exact screen coordinates [16, 48] x [16, 48] on 64x64
    t0 = make_flat_triangle(Vec3(-1.0, -1.0, -2.0), Vec3(1.0, -1.0, -2.0), Vec3(1.0, 1.0, -2.0))
    t1 = make_flat_triangle(Vec3(-1.0, -1.0, -2.0), Vec3(1.0, 1.0, -2.0), Vec3(-1.0, 1.0, -2.0))
    buf = rasterize_scene(Scene(triangles=(t0, t1), materials=(Material(),)), cam, 64, 64)
    # Every single interior pixel in [16..47] x [16..47] including the diagonal must be covered (no cracks)
    assert np.all(buf.tri_id[16:48, 16:48] >= 0)

    # Triangle behind camera (+Z) and triangle beyond far plane (-25.0) must write 0 pixels
    behind = make_flat_triangle(Vec3(-1.0, -1.0, 3.0), Vec3(1.0, -1.0, 3.0), Vec3(0.0, 1.0, 3.0))
    beyond_far = make_flat_triangle(Vec3(-2.0, -2.0, -25.0), Vec3(2.0, -2.0, -25.0), Vec3(0.0, 2.0, -25.0))
    buf_clip = RenderBuffer.create(64, 64)
    assert rasterize_triangle(behind, 0, cam, buf_clip) == 0
    assert rasterize_triangle(beyond_far, 1, cam, buf_clip) == 0
    assert np.all(buf_clip.tri_id == -1)


def test_feature_06_blinn_phong_diffuse_and_distance_attenuation() -> None:
    mat = Material(albedo=Vec3(0.8, 0.4, 0.2), ambient=0.1, diffuse=0.75, specular=0.0, shininess=16.0)
    point = Vec3(0.0, 0.0, 0.0)
    normal = Vec3(0.0, 1.0, 0.0)
    view_pos = Vec3(0.0, 5.0, 0.0)

    # Overhead light at d=2.0 with quadratic attenuation: 1 / (1 + 0.25*2 + 0.25*4) = 1 / 2.5 = 0.4
    light_0 = PointLight(
        position=Vec3(0.0, 2.0, 0.0),
        color=Vec3(1.0, 1.0, 1.0),
        intensity=2.0,
        attenuation_constant=1.0,
        attenuation_linear=0.25,
        attenuation_quadratic=0.25,
    )
    c0 = shade_point(point, normal, view_pos, mat, [light_0])
    # Expected = albedo * (0.1 + 0.75 * 1.0 * 2.0 * 0.4) = albedo * 0.7
    assert c0.x == pytest.approx(0.8 * 0.7, abs=1e-3)
    assert c0.y == pytest.approx(0.4 * 0.7, abs=1e-3)
    assert c0.z == pytest.approx(0.2 * 0.7, abs=1e-3)

    # 60-degree incidence at d=2.0: cos(60 deg) = 0.5 -> expected = albedo * (0.1 + 0.75 * 0.5 * 0.8) = albedo * 0.4
    light_60 = PointLight(
        position=Vec3(math.sqrt(3.0), 1.0, 0.0),
        color=Vec3(1.0, 1.0, 1.0),
        intensity=2.0,
        attenuation_constant=1.0,
        attenuation_linear=0.25,
        attenuation_quadratic=0.25,
    )
    c60 = shade_point(point, normal, view_pos, mat, [light_60])
    assert c60.x == pytest.approx(0.8 * 0.4, abs=1e-3)
    assert c60.y == pytest.approx(0.4 * 0.4, abs=1e-3)
    assert c60.z == pytest.approx(0.2 * 0.4, abs=1e-3)


def test_feature_07_blinn_phong_halfway_specular_highlight() -> None:
    mat = Material(
        albedo=Vec3(0.2, 0.3, 0.4),
        ambient=0.1,
        diffuse=0.5,
        specular=0.8,
        shininess=32.0,
        specular_color=Vec3(1.0, 1.0, 1.0),
    )
    point = Vec3(0.0, 0.0, 0.0)
    normal = Vec3(0.0, 1.0, 0.0)
    # Symmetric L and V at 45 deg => halfway vector H == (0, 1, 0) == N => (N.H)^32 == 1.0
    light = PointLight(position=Vec3(2.0, 2.0, 0.0), color=Vec3(1.0, 1.0, 1.0), intensity=1.0)
    view_mirror = Vec3(-2.0, 2.0, 0.0)
    c_peak = shade_point(point, normal, view_mirror, mat, [light])
    ndotl = math.sqrt(0.5)
    expected_r = min(1.0, 0.2 * 0.1 + 0.2 * 0.5 * ndotl + 1.0 * 0.8 * 1.0)
    expected_g = min(1.0, 0.3 * 0.1 + 0.3 * 0.5 * ndotl + 1.0 * 0.8 * 1.0)
    expected_b = min(1.0, 0.4 * 0.1 + 0.4 * 0.5 * ndotl + 1.0 * 0.8 * 1.0)
    assert c_peak.x == pytest.approx(expected_r, abs=1e-3)
    assert c_peak.y == pytest.approx(expected_g, abs=1e-3)
    assert c_peak.z == pytest.approx(expected_b, abs=1e-3)

    # Back-lit surface (light below plane, N.L < 0) must return ambient-only
    back_light = PointLight(position=Vec3(0.0, -3.0, 0.0), intensity=3.0)
    c_back = shade_point(point, normal, view_mirror, mat, [back_light])
    assert c_back.x == pytest.approx(0.02, abs=1e-5)
    assert c_back.y == pytest.approx(0.03, abs=1e-5)
    assert c_back.z == pytest.approx(0.04, abs=1e-5)


def test_feature_08_hard_shadow_ray_occlusion_and_zero_acne() -> None:
    # Receiver floor at y=0 (x in [-4, 4], z in [-4, 4])
    f0 = make_flat_triangle(Vec3(-4.0, 0.0, 4.0), Vec3(4.0, 0.0, 4.0), Vec3(4.0, 0.0, -4.0))
    f1 = make_flat_triangle(Vec3(-4.0, 0.0, 4.0), Vec3(4.0, 0.0, -4.0), Vec3(-4.0, 0.0, -4.0))
    # Floating occluder blocker at y=2 covering x in [-2.5, -0.2], z in [-2, 2]
    b0 = make_flat_triangle(Vec3(-2.5, 2.0, 2.0), Vec3(-0.2, 2.0, 2.0), Vec3(-0.2, 2.0, -2.0))
    b1 = make_flat_triangle(Vec3(-2.5, 2.0, 2.0), Vec3(-0.2, 2.0, -2.0), Vec3(-2.5, 2.0, -2.0))
    bvh = BVHAccelerator([f0, f1, b0, b1])

    light = PointLight(position=Vec3(0.0, 5.0, 0.0), color=Vec3(1.0, 1.0, 1.0), intensity=1.0)
    mat = Material(albedo=Vec3(0.8, 0.8, 0.8), ambient=0.1, diffuse=0.85, specular=0.0)
    normal = Vec3(0.0, 1.0, 0.0)
    view_pos = Vec3(0.0, 4.0, 6.0)

    # Point directly under occluder MUST be shadowed (ambient-only = 0.08)
    shadowed_pt = Vec3(-1.0, 0.0, 0.0)
    assert is_in_shadow(shadowed_pt, normal, light.position, bvh) is True
    c_shadow = shade_point(shadowed_pt, normal, view_pos, mat, [light], bvh=bvh)
    assert c_shadow.x == pytest.approx(0.08, abs=1e-4)

    # 25 unoccluded sample points on the exact receiver mesh must show ZERO shadow acne
    for ix in range(5):
        for iz in range(5):
            pt = Vec3(0.5 + ix * 0.5, 0.0, -1.5 + iz * 0.75)
            assert is_in_shadow(pt, normal, light.position, bvh) is False
            c_lit = shade_point(pt, normal, view_pos, mat, [light], bvh=bvh)
            assert (c_lit.x - c_shadow.x) > 0.35


def test_feature_09_sah_bvh_tree_structure_and_non_degenerate_splits() -> None:
    tris, centers = _build_eight_cluster_scene()
    assert len(tris) == 240
    bvh = BVHAccelerator(tris, max_leaf_size=4, num_bins=12)
    assert bvh.stats.nodes_built > 15
    assert bvh.stats.leaf_count >= 8
    assert bvh.stats.max_depth >= 3

    ray = Ray(Vec3(0.0, 0.0, 0.0), centers[0].normalized())
    hit = bvh.intersect(ray)
    assert hit is not None
    assert bvh.stats.aabb_tests > 0


def test_feature_10_sah_bvh_closest_hit_bit_exact_parity_256_rays() -> None:
    tris, centers = _build_eight_cluster_scene()
    rays = _build_256_probe_rays(centers)
    assert len(rays) == 256

    bvh = BVHAccelerator(tris, max_leaf_size=4, num_bins=12)
    hit_count = 0
    for ray in rays:
        got = bvh.intersect(ray)
        ref = intersect_bruteforce(tris, ray)
        if ref is None:
            assert got is None
        else:
            hit_count += 1
            assert got is not None
            assert got.tri_idx == ref.tri_idx
            assert got.t == ref.t
            assert got.bary == ref.bary

    assert hit_count >= 120
    assert bvh.stats.nodes_built > 15
    assert bvh.stats.aabb_tests > 0


def test_feature_11_sah_bvh_traversal_efficiency_under_25_percent() -> None:
    tris, centers = _build_eight_cluster_scene()
    rays = _build_256_probe_rays(centers)
    bvh = BVHAccelerator(tris, max_leaf_size=4, num_bins=12)
    bvh.reset_stats()
    for ray in rays:
        bvh.intersect(ray)
    assert bvh.stats.rays_cast == 256
    avg_tri_tests = bvh.stats.triangle_tests / bvh.stats.rays_cast
    assert avg_tri_tests <= 0.25 * len(tris)


def test_feature_12_sah_bvh_any_hit_shadow_early_exit() -> None:
    tris, centers = _build_eight_cluster_scene()
    rays = _build_256_probe_rays(centers)[:128]
    bvh = BVHAccelerator(tris, max_leaf_size=4, num_bins=12)
    bvh.reset_stats()

    true_hits = 0
    clamped_misses = 0
    for idx, ray in enumerate(rays):
        ref = intersect_bruteforce(tris, ray)
        # Alternate full distance and half-distance t_max to verify t_max clipping
        t_limit = (ref.t * 0.5) if (ref is not None and idx % 3 == 0) else 25.0
        expected = ref is not None and ref.t <= t_limit
        got = bvh.any_hit(ray, t_min=1e-6, t_max=t_limit)
        assert got is expected
        if expected:
            true_hits += 1
        elif ref is not None:
            clamped_misses += 1

    assert true_hits >= 40
    assert clamped_misses >= 15
    avg_tri_tests = bvh.stats.triangle_tests / bvh.stats.rays_cast
    assert avg_tri_tests <= 0.25 * len(tris)


def test_feature_13_sah_bvh_degenerate_and_coplanar_edge_cases() -> None:
    # Empty scene
    empty_bvh = BVHAccelerator([])
    r0 = Ray(Vec3(0.0, 0.0, 0.0), Vec3(0.0, 0.0, -1.0))
    assert empty_bvh.intersect(r0) is None
    assert empty_bvh.any_hit(r0) is False

    # Single triangle
    single = make_flat_triangle(Vec3(-1.0, -1.0, -3.0), Vec3(1.0, -1.0, -3.0), Vec3(0.0, 1.0, -3.0))
    one_bvh = BVHAccelerator([single])
    assert one_bvh.intersect(r0) == intersect_bruteforce([single], r0)

    # 32 coplanar triangles with identical centroids + 32 spatially separated triangles
    coplanar = [
        make_flat_triangle(
            Vec3(-1.0, -1.0, -4.0),
            Vec3(1.0, -1.0, -4.0),
            Vec3(0.0, 1.0, -4.0),
        )
        for _ in range(32)
    ]
    separated = [
        make_flat_triangle(
            Vec3(3.0 + i * 0.5, -0.5, -4.0),
            Vec3(3.4 + i * 0.5, -0.5, -4.0),
            Vec3(3.2 + i * 0.5, 0.5, -4.0),
        )
        for i in range(32)
    ]
    mixed = coplanar + separated
    mixed_bvh = BVHAccelerator(mixed, max_leaf_size=4, num_bins=12)
    assert mixed_bvh.stats.nodes_built > 5

    for probe_x in [0.0, 3.2, 6.2, 12.2, -5.0]:
        ray = Ray(Vec3(probe_x, 0.0, 0.0), Vec3(0.0, 0.0, -1.0))
        assert mixed_bvh.intersect(ray) == intersect_bruteforce(mixed, ray)
    assert mixed_bvh.stats.aabb_tests > 0


def test_feature_14_full_integrated_render_scene_invariants() -> None:
    cam = Camera(
        position=Vec3(0.0, 3.5, 6.0),
        target=Vec3(0.0, 0.5, -1.0),
        fov_y_deg=50.0,
        aspect=1.0,
        near=0.5,
        far=40.0,
    )
    floor_mat = Material(albedo=Vec3(0.75, 0.75, 0.75), ambient=0.1, diffuse=0.85, specular=0.0)
    glossy_mat = Material(albedo=Vec3(0.2, 0.4, 0.7), ambient=0.1, diffuse=0.6, specular=0.7, shininess=32.0)

    # Large floor at y=0
    tris = (
        make_flat_triangle(Vec3(-5.0, 0.0, 4.0), Vec3(5.0, 0.0, 4.0), Vec3(5.0, 0.0, -6.0), material_id=0),
        make_flat_triangle(Vec3(-5.0, 0.0, 4.0), Vec3(5.0, 0.0, -6.0), Vec3(-5.0, 0.0, -6.0), material_id=0),
        # Elevated glossy blocker casting a hard shadow on the left side of the floor
        make_flat_triangle(Vec3(-2.4, 1.8, 1.2), Vec3(-0.3, 1.8, 1.2), Vec3(-0.3, 1.8, -1.5), material_id=1),
        make_flat_triangle(Vec3(-2.4, 1.8, 1.2), Vec3(-0.3, 1.8, -1.5), Vec3(-2.4, 1.8, -1.5), material_id=1),
    )
    lights = (
        PointLight(
            position=Vec3(-1.2, 5.5, 0.0),
            color=Vec3(1.0, 0.98, 0.95),
            intensity=1.2,
            attenuation_constant=1.0,
            attenuation_linear=0.02,
            attenuation_quadratic=0.005,
        ),
    )
    bg = Vec3(0.05, 0.07, 0.12)
    scene = Scene(triangles=tris, materials=(floor_mat, glossy_mat), lights=lights, background=bg)

    buf1 = render_scene(scene, cam, width=48, height=48, cast_shadows=True)
    buf2 = render_scene(scene, cam, width=48, height=48, cast_shadows=True)
    assert np.array_equal(buf1.color, buf2.color)
    assert np.array_equal(buf1.depth, buf2.depth)
    assert np.all((buf1.color >= 0.0) & (buf1.color <= 1.0))

    # Background pixels retain exact background color
    bg_mask = buf1.tri_id == -1
    assert np.any(bg_mask)
    assert np.allclose(buf1.color[bg_mask], [bg.x, bg.y, bg.z])

    # Floor pixels directly under blocker (x in [-2.0, -0.6], y~0, z in [-1.0, 0.8]) vs lit right floor (x in [1.0, 3.0])
    floor_mask = (buf1.tri_id == 0) | (buf1.tri_id == 1)
    shadow_region = (
        floor_mask
        & (buf1.world_pos[:, :, 0] >= -2.0)
        & (buf1.world_pos[:, :, 0] <= -0.6)
        & (buf1.world_pos[:, :, 2] >= -1.0)
        & (buf1.world_pos[:, :, 2] <= 0.8)
    )
    lit_region = (
        floor_mask
        & (buf1.world_pos[:, :, 0] >= 1.0)
        & (buf1.world_pos[:, :, 0] <= 3.0)
        & (buf1.world_pos[:, :, 2] >= -1.0)
        & (buf1.world_pos[:, :, 2] <= 0.8)
    )
    assert int(np.sum(shadow_region)) >= 8
    assert int(np.sum(lit_region)) >= 12
    mean_shadow_lum = float(np.mean(buf1.color[shadow_region]))
    mean_lit_lum = float(np.mean(buf1.color[lit_region]))
    assert mean_lit_lum - mean_shadow_lum > 0.25
