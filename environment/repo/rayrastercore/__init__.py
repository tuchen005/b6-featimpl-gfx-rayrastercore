"""RayRasterCore: hybrid perspective rasterizer, Blinn-Phong shader, and SAH BVH ray tracer."""

from __future__ import annotations

from .bvh import BVHAccelerator, BVHStats
from .rasterizer import rasterize_scene, rasterize_triangle
from .scene import (
    AABB,
    Camera,
    HitRecord,
    Material,
    PointLight,
    ProjectedVertex,
    Ray,
    RenderBuffer,
    Scene,
    Triangle,
    Vec3,
    intersect_bruteforce,
    make_flat_triangle,
    moller_trumbore,
    project_vertex,
    ray_aabb_intersect,
)
from .shading import SHADOW_EPSILON, is_in_shadow, render_scene, shade_point

__all__ = [
    "AABB",
    "SHADOW_EPSILON",
    "BVHAccelerator",
    "BVHStats",
    "Camera",
    "HitRecord",
    "Material",
    "PointLight",
    "ProjectedVertex",
    "Ray",
    "RenderBuffer",
    "Scene",
    "Triangle",
    "Vec3",
    "intersect_bruteforce",
    "is_in_shadow",
    "make_flat_triangle",
    "moller_trumbore",
    "project_vertex",
    "rasterize_scene",
    "rasterize_triangle",
    "ray_aabb_intersect",
    "render_scene",
    "shade_point",
]
