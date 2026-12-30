"""BVH ray-tracing acceleration structure (baseline naive linear-scan stub)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .scene import HitRecord, Ray, Triangle, moller_trumbore


@dataclass
class BVHStats:
    """Instrumentation counters tracking BVH build geometry and traversal work."""

    triangle_tests: int = 0
    aabb_tests: int = 0
    rays_cast: int = 0
    nodes_built: int = 0
    leaf_count: int = 0
    max_depth: int = 0


class BVHAccelerator:
    """Baseline accelerator performing brute-force linear scans without a SAH BVH tree."""

    def __init__(
        self,
        triangles: Sequence[Triangle],
        max_leaf_size: int = 4,
        num_bins: int = 12,
    ) -> None:
        self._triangles: tuple[Triangle, ...] = tuple(triangles)
        self._max_leaf_size = max_leaf_size
        self._num_bins = num_bins
        has_tris = len(self._triangles) > 0
        self.stats = BVHStats(
            nodes_built=1 if has_tris else 0,
            leaf_count=1 if has_tris else 0,
            max_depth=1 if has_tris else 0,
        )

    def reset_stats(self) -> None:
        """Reset per-query ray/AABB/triangle test counters while retaining build metrics."""
        self.stats.triangle_tests = 0
        self.stats.aabb_tests = 0
        self.stats.rays_cast = 0

    def intersect(
        self,
        ray: Ray,
        t_min: float = 1e-6,
        t_max: float = float("inf"),
    ) -> HitRecord | None:
        """Find closest ray-triangle intersection (baseline naive O(N) linear scan)."""
        self.stats.rays_cast += 1
        best: HitRecord | None = None
        best_t = t_max
        for idx, tri in enumerate(self._triangles):
            self.stats.triangle_tests += 1
            hit = moller_trumbore(ray, tri, tri_idx=idx, t_min=t_min, t_max=best_t)
            if hit is not None and (
                best is None or hit.t < best.t or (hit.t == best.t and hit.tri_idx < best.tri_idx)
            ):
                best = hit
                best_t = hit.t
        return best

    def any_hit(
        self,
        ray: Ray,
        t_min: float = 1e-6,
        t_max: float = float("inf"),
    ) -> bool:
        """Return True if any triangle intersects the ray in [t_min, t_max] (baseline scan)."""
        self.stats.rays_cast += 1
        for idx, tri in enumerate(self._triangles):
            self.stats.triangle_tests += 1
            if moller_trumbore(ray, tri, tri_idx=idx, t_min=t_min, t_max=t_max) is not None:
                return True
        return False
