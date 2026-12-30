"""Blinn-Phong shading and shadow-ray visibility (baseline ambient-only flat stub)."""

from __future__ import annotations

from collections.abc import Sequence

from .bvh import BVHAccelerator
from .rasterizer import rasterize_scene
from .scene import Camera, Material, PointLight, RenderBuffer, Scene, Vec3

SHADOW_EPSILON: float = 1e-4


def is_in_shadow(
    point: Vec3,
    normal: Vec3,
    light_pos: Vec3,
    bvh: BVHAccelerator,
    epsilon: float = SHADOW_EPSILON,
) -> bool:
    """Baseline shadow visibility stub (always reports unoccluded)."""
    _ = (point, normal, light_pos, bvh, epsilon)
    return False


def shade_point(
    point: Vec3,
    normal: Vec3,
    view_pos: Vec3,
    material: Material,
    lights: Sequence[PointLight],
    bvh: BVHAccelerator | None = None,
    shadow_epsilon: float = SHADOW_EPSILON,
) -> Vec3:
    """Baseline flat shader returning ambient-only albedo without diffuse/specular or shadows."""
    _ = (point, normal, view_pos, lights, bvh, shadow_epsilon)
    c = material.albedo * material.ambient
    return Vec3(
        min(max(c.x, 0.0), 1.0),
        min(max(c.y, 0.0), 1.0),
        min(max(c.z, 0.0), 1.0),
    )


def render_scene(
    scene: Scene,
    camera: Camera,
    width: int,
    height: int,
    *,
    cast_shadows: bool = True,
    bvh: BVHAccelerator | None = None,
) -> RenderBuffer:
    """Rasterize scene triangles and shade covered pixels into a RenderBuffer."""
    buffer = rasterize_scene(scene, camera, width, height)
    accel = bvh if bvh is not None else (BVHAccelerator(scene.triangles) if cast_shadows else None)
    for py in range(height):
        for px in range(width):
            tid = int(buffer.tri_id[py, px])
            if tid < 0:
                continue
            tri = scene.triangles[tid]
            mat = scene.materials[tri.material_id]
            pos = Vec3.from_array(buffer.world_pos[py, px])
            nrm = Vec3.from_array(buffer.world_normal[py, px])
            rgb = shade_point(pos, nrm, camera.position, mat, scene.lights, bvh=accel)
            buffer.color[py, px] = (rgb.x, rgb.y, rgb.z)
    return buffer
