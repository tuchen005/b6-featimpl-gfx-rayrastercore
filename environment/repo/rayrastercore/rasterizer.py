"""Triangle rasterizer (baseline naive affine stub without Z-buffer or 1/w correction)."""

from __future__ import annotations

import math

from .scene import Camera, RenderBuffer, Scene, Triangle, project_vertex


def _edge(ax: float, ay: float, bx: float, by: float, px: float, py: float) -> float:
    """Compute signed 2D edge function for oriented edge (a -> b) at point p."""
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax)


def rasterize_triangle(
    tri: Triangle,
    tri_idx: int,
    camera: Camera,
    buffer: RenderBuffer,
) -> int:
    """Baseline painter's-order affine rasterizer lacking Z-buffer occlusion and 1/w correction."""
    p0 = project_vertex(tri.v0, camera, buffer.width, buffer.height)
    p1 = project_vertex(tri.v1, camera, buffer.width, buffer.height)
    p2 = project_vertex(tri.v2, camera, buffer.width, buffer.height)
    area = _edge(p0.x_screen, p0.y_screen, p1.x_screen, p1.y_screen, p2.x_screen, p2.y_screen)
    if abs(area) < 1e-12:
        return 0

    min_x = max(0, math.floor(min(p0.x_screen, p1.x_screen, p2.x_screen)))
    max_x = min(buffer.width - 1, math.ceil(max(p0.x_screen, p1.x_screen, p2.x_screen)))
    min_y = max(0, math.floor(min(p0.y_screen, p1.y_screen, p2.y_screen)))
    max_y = min(buffer.height - 1, math.ceil(max(p0.y_screen, p1.y_screen, p2.y_screen)))

    written = 0
    for py in range(min_y, max_y + 1):
        cy = py + 0.5
        for px in range(min_x, max_x + 1):
            cx = px + 0.5
            w0 = _edge(p1.x_screen, p1.y_screen, p2.x_screen, p2.y_screen, cx, cy) / area
            w1 = _edge(p2.x_screen, p2.y_screen, p0.x_screen, p0.y_screen, cx, cy) / area
            w2 = _edge(p0.x_screen, p0.y_screen, p1.x_screen, p1.y_screen, cx, cy) / area
            if w0 >= 0.0 and w1 >= 0.0 and w2 >= 0.0:
                bary = (w0, w1, w2)
                uv = tri.interpolate_uv(bary)
                pos = tri.interpolate_position(bary)
                nrm = tri.interpolate_normal(bary)
                buffer.depth[py, px] = w0 * p0.depth + w1 * p1.depth + w2 * p2.depth
                buffer.uv[py, px] = (uv[0], uv[1])
                buffer.world_pos[py, px] = (pos.x, pos.y, pos.z)
                buffer.world_normal[py, px] = (nrm.x, nrm.y, nrm.z)
                buffer.tri_id[py, px] = tri_idx
                written += 1
    return written


def rasterize_scene(
    scene: Scene,
    camera: Camera,
    width: int,
    height: int,
) -> RenderBuffer:
    """Rasterize all scene triangles into a fresh RenderBuffer."""
    buffer = RenderBuffer.create(width, height, background=scene.background)
    for tri_idx, tri in enumerate(scene.triangles):
        rasterize_triangle(tri, tri_idx, camera, buffer)
    return buffer
