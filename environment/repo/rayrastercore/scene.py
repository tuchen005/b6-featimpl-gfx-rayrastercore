"""Core 3D math primitives, camera transforms, projection, AABB, and ray-triangle intersection."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class Vec3:
    """Immutable 3D floating-point vector."""

    x: float
    y: float
    z: float

    def __add__(self, other: Vec3) -> Vec3:
        return Vec3(self.x + other.x, self.y + other.y, self.z + other.z)

    def __sub__(self, other: Vec3) -> Vec3:
        return Vec3(self.x - other.x, self.y - other.y, self.z - other.z)

    def __mul__(self, scalar: float) -> Vec3:
        return Vec3(self.x * scalar, self.y * scalar, self.z * scalar)

    def __rmul__(self, scalar: float) -> Vec3:
        return self.__mul__(scalar)

    def __neg__(self) -> Vec3:
        return Vec3(-self.x, -self.y, -self.z)

    def dot(self, other: Vec3) -> float:
        """Return the scalar dot product with another Vec3."""
        return self.x * other.x + self.y * other.y + self.z * other.z

    def cross(self, other: Vec3) -> Vec3:
        """Return the 3D cross product self x other."""
        return Vec3(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )

    def hadamard(self, other: Vec3) -> Vec3:
        """Return the component-wise product of two Vec3 instances."""
        return Vec3(self.x * other.x, self.y * other.y, self.z * other.z)

    def length_sq(self) -> float:
        """Return the squared Euclidean norm."""
        return self.dot(self)

    def length(self) -> float:
        """Return the Euclidean norm."""
        return math.sqrt(self.length_sq())

    def normalized(self) -> Vec3:
        """Return a unit-length Vec3, or zero vector if degenerate."""
        mag = self.length()
        if mag < 1e-12:
            return Vec3(0.0, 0.0, 0.0)
        inv = 1.0 / mag
        return Vec3(self.x * inv, self.y * inv, self.z * inv)

    def axis(self, idx: int) -> float:
        """Return the coordinate along axis 0 (x), 1 (y), or 2 (z)."""
        if idx == 0:
            return self.x
        if idx == 1:
            return self.y
        return self.z

    def to_array(self) -> np.ndarray:
        """Convert to a shape-(3,) float64 NumPy array."""
        return np.array([self.x, self.y, self.z], dtype=np.float64)

    @classmethod
    def from_array(cls, arr: np.ndarray) -> Vec3:
        """Construct a Vec3 from a 3-element array-like object."""
        return cls(float(arr[0]), float(arr[1]), float(arr[2]))


@dataclass(frozen=True, slots=True)
class Ray:
    """3D parametric ray P(t) = origin + t * direction."""

    origin: Vec3
    direction: Vec3

    def at(self, t: float) -> Vec3:
        """Evaluate the point along the ray at parameter t."""
        return self.origin + self.direction * t


@dataclass(frozen=True, slots=True)
class AABB:
    """Axis-aligned bounding box in 3D world space."""

    min_pt: Vec3
    max_pt: Vec3

    @classmethod
    def empty(cls) -> AABB:
        """Return an empty inverted bounding box identity element."""
        inf = float("inf")
        return cls(Vec3(inf, inf, inf), Vec3(-inf, -inf, -inf))

    def is_empty(self) -> bool:
        """Return True if the box has inverted bounds along any axis."""
        return (
            self.min_pt.x > self.max_pt.x
            or self.min_pt.y > self.max_pt.y
            or self.min_pt.z > self.max_pt.z
        )

    def extent(self) -> Vec3:
        """Return side lengths along x, y, z (clamped to >= 0)."""
        if self.is_empty():
            return Vec3(0.0, 0.0, 0.0)
        return Vec3(
            max(0.0, self.max_pt.x - self.min_pt.x),
            max(0.0, self.max_pt.y - self.min_pt.y),
            max(0.0, self.max_pt.z - self.min_pt.z),
        )

    def centroid(self) -> Vec3:
        """Return the geometric midpoint of the bounding box."""
        return (self.min_pt + self.max_pt) * 0.5

    def surface_area(self) -> float:
        """Return total surface area 2 * (dx*dy + dy*dz + dz*dx)."""
        if self.is_empty():
            return 0.0
        ext = self.extent()
        return 2.0 * (ext.x * ext.y + ext.y * ext.z + ext.z * ext.x)

    def union(self, other: AABB) -> AABB:
        """Return the smallest AABB enclosing both self and other."""
        if self.is_empty():
            return other
        if other.is_empty():
            return self
        return AABB(
            Vec3(
                min(self.min_pt.x, other.min_pt.x),
                min(self.min_pt.y, other.min_pt.y),
                min(self.min_pt.z, other.min_pt.z),
            ),
            Vec3(
                max(self.max_pt.x, other.max_pt.x),
                max(self.max_pt.y, other.max_pt.y),
                max(self.max_pt.z, other.max_pt.z),
            ),
        )

    def expand_point(self, pt: Vec3) -> AABB:
        """Return the smallest AABB enclosing self and pt."""
        return self.union(AABB(pt, pt))

    @classmethod
    def from_points(cls, points: Sequence[Vec3]) -> AABB:
        """Return the tight AABB enclosing a sequence of 3D points."""
        if not points:
            return cls.empty()
        min_x = min(p.x for p in points)
        min_y = min(p.y for p in points)
        min_z = min(p.z for p in points)
        max_x = max(p.x for p in points)
        max_y = max(p.y for p in points)
        max_z = max(p.z for p in points)
        return cls(Vec3(min_x, min_y, min_z), Vec3(max_x, max_y, max_z))


@dataclass(frozen=True, slots=True)
class Material:
    """Blinn-Phong surface reflectance parameters."""

    albedo: Vec3 = Vec3(0.8, 0.8, 0.8)
    ambient: float = 0.1
    diffuse: float = 0.8
    specular: float = 0.5
    shininess: float = 32.0
    specular_color: Vec3 = Vec3(1.0, 1.0, 1.0)


@dataclass(frozen=True, slots=True)
class Triangle:
    """Indexed 3D triangle with per-vertex positions, normals, UVs, and material ID."""

    v0: Vec3
    v1: Vec3
    v2: Vec3
    n0: Vec3
    n1: Vec3
    n2: Vec3
    uv0: tuple[float, float] = (0.0, 0.0)
    uv1: tuple[float, float] = (1.0, 0.0)
    uv2: tuple[float, float] = (0.0, 1.0)
    material_id: int = 0

    def bounds(self) -> AABB:
        """Return the world-space AABB enclosing this triangle."""
        return AABB.from_points((self.v0, self.v1, self.v2))

    def centroid(self) -> Vec3:
        """Return the triangle's vertex centroid."""
        return (self.v0 + self.v1 + self.v2) * (1.0 / 3.0)

    def geometric_normal(self) -> Vec3:
        """Return the unit geometric face normal (v1 - v0) x (v2 - v0)."""
        return (self.v1 - self.v0).cross(self.v2 - self.v0).normalized()

    def interpolate_position(self, bary: tuple[float, float, float]) -> Vec3:
        """Interpolate world-space position from barycentric weights (w0, w1, w2)."""
        w0, w1, w2 = bary
        return self.v0 * w0 + self.v1 * w1 + self.v2 * w2

    def interpolate_normal(self, bary: tuple[float, float, float]) -> Vec3:
        """Interpolate and normalize vertex normals using barycentric weights."""
        w0, w1, w2 = bary
        return (self.n0 * w0 + self.n1 * w1 + self.n2 * w2).normalized()

    def interpolate_uv(self, bary: tuple[float, float, float]) -> tuple[float, float]:
        """Interpolate texture coordinates using barycentric weights."""
        w0, w1, w2 = bary
        u = w0 * self.uv0[0] + w1 * self.uv1[0] + w2 * self.uv2[0]
        v = w0 * self.uv0[1] + w1 * self.uv1[1] + w2 * self.uv2[1]
        return (u, v)


def make_flat_triangle(
    v0: Vec3,
    v1: Vec3,
    v2: Vec3,
    uv0: tuple[float, float] = (0.0, 0.0),
    uv1: tuple[float, float] = (1.0, 0.0),
    uv2: tuple[float, float] = (0.0, 1.0),
    material_id: int = 0,
) -> Triangle:
    """Create a Triangle whose three vertex normals equal its unit geometric normal."""
    normal = (v1 - v0).cross(v2 - v0).normalized()
    return Triangle(
        v0=v0,
        v1=v1,
        v2=v2,
        n0=normal,
        n1=normal,
        n2=normal,
        uv0=uv0,
        uv1=uv1,
        uv2=uv2,
        material_id=material_id,
    )


@dataclass(frozen=True, slots=True)
class PointLight:
    """Isotropic 3D point light source with quadratic distance attenuation."""

    position: Vec3
    color: Vec3 = Vec3(1.0, 1.0, 1.0)
    intensity: float = 1.0
    attenuation_constant: float = 1.0
    attenuation_linear: float = 0.0
    attenuation_quadratic: float = 0.0


@dataclass(frozen=True, slots=True)
class Scene:
    """Immutable 3D scene description combining geometry, materials, and lights."""

    triangles: tuple[Triangle, ...]
    materials: tuple[Material, ...]
    lights: tuple[PointLight, ...] = ()
    background: Vec3 = Vec3(0.0, 0.0, 0.0)


@dataclass(frozen=True, slots=True)
class Camera:
    """Right-handed perspective pinhole camera looking down -Z in view space."""

    position: Vec3
    target: Vec3
    up: Vec3 = Vec3(0.0, 1.0, 0.0)
    fov_y_deg: float = 60.0
    aspect: float = 1.0
    near: float = 0.1
    far: float = 100.0

    def basis_vectors(self) -> tuple[Vec3, Vec3, Vec3]:
        """Return orthonormal (right, true_up, forward) camera basis vectors."""
        forward = (self.target - self.position).normalized()
        right = forward.cross(self.up).normalized()
        true_up = right.cross(forward).normalized()
        return (right, true_up, forward)

    def view_matrix(self) -> np.ndarray:
        """Return the 4x4 world-to-view transformation matrix."""
        right, true_up, forward = self.basis_vectors()
        pos = self.position
        return np.array(
            [
                [right.x, right.y, right.z, -right.dot(pos)],
                [true_up.x, true_up.y, true_up.z, -true_up.dot(pos)],
                [-forward.x, -forward.y, -forward.z, forward.dot(pos)],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    def projection_matrix(self) -> np.ndarray:
        """Return the 4x4 right-handed perspective projection matrix (z_ndc in [-1, 1])."""
        f = 1.0 / math.tan(math.radians(self.fov_y_deg) * 0.5)
        nf = self.far - self.near
        return np.array(
            [
                [f / self.aspect, 0.0, 0.0, 0.0],
                [0.0, f, 0.0, 0.0],
                [0.0, 0.0, -(self.far + self.near) / nf, -(2.0 * self.far * self.near) / nf],
                [0.0, 0.0, -1.0, 0.0],
            ],
            dtype=np.float64,
        )

    def view_projection_matrix(self) -> np.ndarray:
        """Return the combined 4x4 projection @ view matrix."""
        return self.projection_matrix() @ self.view_matrix()

    def pixel_ray(self, col: int, row: int, width: int, height: int) -> Ray:
        """Generate a world-space unit primary ray through pixel center (col+0.5, row+0.5)."""
        right, true_up, forward = self.basis_vectors()
        tan_half = math.tan(math.radians(self.fov_y_deg) * 0.5)
        x_ndc = 2.0 * (col + 0.5) / float(width) - 1.0
        y_ndc = 1.0 - 2.0 * (row + 0.5) / float(height)
        direction = (
            forward
            + right * (x_ndc * self.aspect * tan_half)
            + true_up * (y_ndc * tan_half)
        ).normalized()
        return Ray(origin=self.position, direction=direction)


@dataclass(frozen=True, slots=True)
class ProjectedVertex:
    """Screen-space projected vertex retaining clip-space w and 1/w for perspective correction."""

    x_screen: float
    y_screen: float
    z_ndc: float
    inv_w: float
    w_clip: float
    depth: float


@dataclass(frozen=True, slots=True)
class HitRecord:
    """Ray-triangle intersection record."""

    t: float
    tri_idx: int
    bary: tuple[float, float, float]
    point: Vec3
    normal: Vec3
    uv: tuple[float, float]


@dataclass
class RenderBuffer:
    """Per-render framebuffer holding RGB color, Z-buffer depth, and interpolated G-buffer."""

    width: int
    height: int
    color: np.ndarray
    depth: np.ndarray
    uv: np.ndarray
    world_pos: np.ndarray
    world_normal: np.ndarray
    tri_id: np.ndarray

    @classmethod
    def create(
        cls,
        width: int,
        height: int,
        background: Vec3 = Vec3(0.0, 0.0, 0.0),
    ) -> RenderBuffer:
        """Allocate a cleared RenderBuffer initialized to background color and infinite depth."""
        color = np.empty((height, width, 3), dtype=np.float64)
        color[:, :, 0] = background.x
        color[:, :, 1] = background.y
        color[:, :, 2] = background.z
        return cls(
            width=width,
            height=height,
            color=color,
            depth=np.full((height, width), np.inf, dtype=np.float64),
            uv=np.zeros((height, width, 2), dtype=np.float64),
            world_pos=np.zeros((height, width, 3), dtype=np.float64),
            world_normal=np.zeros((height, width, 3), dtype=np.float64),
            tri_id=np.full((height, width), -1, dtype=np.int32),
        )


def project_vertex(
    point: Vec3,
    camera: Camera,
    width: int,
    height: int,
) -> ProjectedVertex:
    """Transform a 3D world-space point into screen space, NDC, depth in [0, 1], and 1/w."""
    vp = camera.view_projection_matrix()
    clip = vp @ np.array([point.x, point.y, point.z, 1.0], dtype=np.float64)
    w_clip = float(clip[3])
    if abs(w_clip) < 1e-12:
        inv_w = 0.0
    else:
        inv_w = 1.0 / w_clip
    x_ndc = float(clip[0]) * inv_w
    y_ndc = float(clip[1]) * inv_w
    z_ndc = float(clip[2]) * inv_w
    x_screen = (x_ndc + 1.0) * 0.5 * float(width)
    y_screen = (1.0 - y_ndc) * 0.5 * float(height)
    depth = 0.5 * (z_ndc + 1.0)
    return ProjectedVertex(
        x_screen=x_screen,
        y_screen=y_screen,
        z_ndc=z_ndc,
        inv_w=inv_w,
        w_clip=w_clip,
        depth=depth,
    )


def _slab_interval(
    origin: float,
    direction: float,
    bmin: float,
    bmax: float,
) -> tuple[float, float] | None:
    """Compute the [t_near, t_far] slab intersection interval along one axis."""
    if abs(direction) < 1e-15:
        if origin < bmin or origin > bmax:
            return None
        return (float("-inf"), float("inf"))
    inv_d = 1.0 / direction
    t_a = (bmin - origin) * inv_d
    t_b = (bmax - origin) * inv_d
    return (t_a, t_b) if t_a <= t_b else (t_b, t_a)


def ray_aabb_intersect(
    ray: Ray,
    box: AABB,
    t_min: float = 1e-6,
    t_max: float = float("inf"),
) -> tuple[bool, float, float]:
    """Test ray against an AABB via slab clipping, returning (hit, t_enter, t_exit)."""
    if box.is_empty():
        return (False, float("inf"), float("-inf"))
    t0 = t_min
    t1 = t_max
    axes = (
        (ray.origin.x, ray.direction.x, box.min_pt.x, box.max_pt.x),
        (ray.origin.y, ray.direction.y, box.min_pt.y, box.max_pt.y),
        (ray.origin.z, ray.direction.z, box.min_pt.z, box.max_pt.z),
    )
    for origin, direction, bmin, bmax in axes:
        slab = _slab_interval(origin, direction, bmin, bmax)
        if slab is None:
            return (False, float("inf"), float("-inf"))
        t0 = max(t0, slab[0])
        t1 = min(t1, slab[1])
        if t1 < t0:
            return (False, float("inf"), float("-inf"))
    return (True, t0, t1)


def moller_trumbore(
    ray: Ray,
    tri: Triangle,
    tri_idx: int = 0,
    t_min: float = 1e-6,
    t_max: float = float("inf"),
) -> HitRecord | None:
    """Double-sided Moller-Trumbore ray-triangle intersection returning HitRecord or None."""
    e1 = tri.v1 - tri.v0
    e2 = tri.v2 - tri.v0
    pvec = ray.direction.cross(e2)
    det = e1.dot(pvec)
    if abs(det) < 1e-12:
        return None
    inv_det = 1.0 / det
    tvec = ray.origin - tri.v0
    u = tvec.dot(pvec) * inv_det
    if u < -1e-9 or u > 1.0 + 1e-9:
        return None
    qvec = tvec.cross(e1)
    v = ray.direction.dot(qvec) * inv_det
    if v < -1e-9 or (u + v) > 1.0 + 1e-9:
        return None
    t = e2.dot(qvec) * inv_det
    if t < t_min or t > t_max:
        return None
    w1 = min(max(u, 0.0), 1.0)
    w2 = min(max(v, 0.0), 1.0)
    w0 = max(0.0, 1.0 - w1 - w2)
    total = w0 + w1 + w2
    bary = (w0 / total, w1 / total, w2 / total)
    return HitRecord(
        t=t,
        tri_idx=tri_idx,
        bary=bary,
        point=ray.at(t),
        normal=tri.interpolate_normal(bary),
        uv=tri.interpolate_uv(bary),
    )


def intersect_bruteforce(
    triangles: Sequence[Triangle],
    ray: Ray,
    t_min: float = 1e-6,
    t_max: float = float("inf"),
) -> HitRecord | None:
    """Exact linear brute-force closest-hit ray intersection oracle."""
    best: HitRecord | None = None
    best_t = t_max
    for idx, tri in enumerate(triangles):
        hit = moller_trumbore(ray, tri, tri_idx=idx, t_min=t_min, t_max=best_t)
        if hit is not None and (
            best is None or hit.t < best.t or (hit.t == best.t and hit.tri_idx < best.tri_idx)
        ):
            best = hit
            best_t = hit.t
    return best
