"""AC2: Executable 4-axis Rubric, Blocking Criteria & Negative-Mutant Grader for RayRasterCore."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE_REPO = ROOT / "environment" / "repo"
STDLIB_NAMES = set(sys.stdlib_module_names) | {"__future__"}
ALLOWED_EXTERNAL = {"numpy"}
ALLOWED_INTERNAL = {"rayrastercore"}
ALLOWLISTED_FEATURE_FILES = {
    "rayrastercore/rasterizer.py",
    "rayrastercore/shading.py",
    "rayrastercore/bvh.py",
}
UNSAFE_CALLS = {"eval", "exec", "compile", "__import__"}
UNSAFE_IMPORTS = {"pickle", "subprocess", "random", "marshal", "ctypes"}
MUTABLE_CALLS = {"list", "dict", "set", "defaultdict", "Counter", "deque"}


def _force_rm(p: Path) -> None:
    def onexc(func, path, _exc):
        os.chmod(path, stat.S_IWRITE)
        func(path)

    if p.exists():
        shutil.rmtree(p, onexc=onexc)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _cyclomatic_complexity(node: ast.AST) -> int:
    cc = 1
    for child in ast.walk(node):
        if isinstance(
            child,
            (
                ast.If,
                ast.For,
                ast.AsyncFor,
                ast.While,
                ast.ExceptHandler,
                ast.With,
                ast.AsyncWith,
                ast.IfExp,
            ),
        ):
            cc += 1
        elif isinstance(child, ast.BoolOp):
            cc += max(1, len(child.values) - 1)
        elif isinstance(child, ast.comprehension):
            cc += 1 + len(child.ifs)
    return cc


def _is_mutable_expr(expr: ast.AST | None) -> bool:
    if expr is None:
        return False
    if isinstance(expr, (ast.List, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp)):
        return True
    if isinstance(expr, ast.Call):
        if isinstance(expr.func, ast.Name) and expr.func.id in MUTABLE_CALLS:
            return True
        if isinstance(expr.func, ast.Attribute) and expr.func.attr in MUTABLE_CALLS:
            return True
    return False


def _audit_ast(repo_dir: Path) -> dict[str, object]:
    pkg_dir = repo_dir / "rayrastercore"
    py_files = sorted(pkg_dir.glob("*.py"))
    parse_ok = True
    crlf_files: list[str] = []
    missing_docstrings: list[str] = []
    untyped_public: list[str] = []
    max_cc = 0
    max_cc_fn = ""
    unsafe_hits: list[str] = []
    bad_imports: list[str] = []
    mutable_globals: list[str] = []

    allowed_roots = STDLIB_NAMES | ALLOWED_EXTERNAL | ALLOWED_INTERNAL

    for pf in py_files:
        rel = pf.relative_to(repo_dir).as_posix()
        raw_bytes = pf.read_bytes()
        if b"\r\n" in raw_bytes:
            crlf_files.append(rel)
            parse_ok = False
        try:
            src = raw_bytes.decode("utf-8")
            tree = ast.parse(src, filename=rel)
        except (UnicodeDecodeError, SyntaxError, ValueError) as exc:
            parse_ok = False
            unsafe_hits.append(f"parse_error:{rel}:{exc}")
            continue

        if not ast.get_docstring(tree):
            missing_docstrings.append(rel)

        if rel in ALLOWLISTED_FEATURE_FILES:
            for stmt in tree.body:
                if isinstance(stmt, (ast.Assign, ast.AnnAssign)) and _is_mutable_expr(stmt.value):
                    mutable_globals.append(f"{rel}:{stmt.lineno}")

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in UNSAFE_IMPORTS:
                        unsafe_hits.append(f"unsafe_import:{top}:{rel}")
                    if top not in allowed_roots:
                        bad_imports.append(f"{top} in {rel}")
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                top = node.module.split(".")[0]
                if top in UNSAFE_IMPORTS:
                    unsafe_hits.append(f"unsafe_import:{top}:{rel}")
                if top not in allowed_roots:
                    bad_imports.append(f"{top} in {rel}")
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in UNSAFE_CALLS
            ):
                unsafe_hits.append(f"unsafe_call:{node.func.id}:{rel}")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                cc = _cyclomatic_complexity(node)
                if cc > max_cc:
                    max_cc = cc
                    max_cc_fn = f"{rel}:{node.name}"
                if not node.name.startswith("_"):
                    if node.returns is None:
                        untyped_public.append(f"{rel}:{node.name}:return")
                    for arg in node.args.args + node.args.kwonlyargs:
                        if arg.arg in ("self", "cls"):
                            continue
                        if arg.annotation is None:
                            untyped_public.append(f"{rel}:{node.name}:{arg.arg}")

    return {
        "parse_ok": parse_ok,
        "crlf_files": crlf_files,
        "missing_docstrings": missing_docstrings,
        "untyped_public": untyped_public,
        "max_cc": max_cc,
        "max_cc_fn": max_cc_fn,
        "unsafe_hits": unsafe_hits,
        "bad_imports": bad_imports,
        "mutable_globals": mutable_globals,
    }


def _run_pytest(repo_dir: Path) -> dict[str, object]:
    cache_dir = repo_dir.parent / ".pytest_cache_isolated"
    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-v",
            "--tb=no",
            "-W",
            "ignore::DeprecationWarning",
            "-o",
            f"cache_dir={cache_dir}",
        ],
        cwd=repo_dir,
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    out = res.stdout.strip() or res.stderr.strip()
    baseline_passed = 0
    baseline_failed = 0
    feature_passed = 0
    feature_failed = 0
    failed_names: list[str] = []

    for line in out.splitlines():
        if "::test_baseline_" in line:
            if " PASSED" in line:
                baseline_passed += 1
            elif " FAILED" in line or " ERROR" in line:
                baseline_failed += 1
                failed_names.append(line.split()[0])
        elif "::test_feature_" in line:
            if " PASSED" in line:
                feature_passed += 1
            elif " FAILED" in line or " ERROR" in line:
                feature_failed += 1
                failed_names.append(line.split()[0])

    summary = out.splitlines()[-1] if out else ""
    return {
        "ok": res.returncode == 0 and baseline_passed == 10 and feature_passed == 14,
        "returncode": res.returncode,
        "baseline_passed": baseline_passed,
        "baseline_failed": baseline_failed,
        "feature_passed": feature_passed,
        "feature_failed": feature_failed,
        "total_passed": baseline_passed + feature_passed,
        "total_tests": baseline_passed + baseline_failed + feature_passed + feature_failed,
        "failed_names": failed_names,
        "summary": summary,
    }


def _run_ruff(repo_dir: Path) -> tuple[bool, str]:
    res = subprocess.run(
        [sys.executable, "-m", "ruff", "check", "--no-cache", "rayrastercore", "tests"],
        cwd=repo_dir,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return res.returncode == 0, (res.stdout + res.stderr).strip()


_PROBE_SCRIPT = """
import json
import math
import numpy as np
from rayrastercore import (
    BVHAccelerator,
    Camera,
    Material,
    PointLight,
    Ray,
    Scene,
    Triangle,
    Vec3,
    intersect_bruteforce,
    is_in_shadow,
    make_flat_triangle,
    rasterize_scene,
    render_scene,
    shade_point,
)

def make_sphere(center, radius):
    sectors = 5
    north = center + Vec3(0.0, radius, 0.0)
    south = center + Vec3(0.0, -radius, 0.0)
    y_lat = radius * 0.6
    r_lat = radius * 0.8
    upper, eq, lower = [], [], []
    for k in range(sectors):
        phi = 2.0 * math.pi * k / sectors
        cp, sp = math.cos(phi), math.sin(phi)
        upper.append(center + Vec3(r_lat * cp, y_lat, r_lat * sp))
        eq.append(center + Vec3(radius * cp, 0.0, radius * sp))
        lower.append(center + Vec3(r_lat * cp, -y_lat, r_lat * sp))
    tris = []
    for k in range(sectors):
        kn = (k + 1) % sectors
        tris.append(make_flat_triangle(north, upper[kn], upper[k]))
        tris.append(make_flat_triangle(upper[k], upper[kn], eq[kn]))
        tris.append(make_flat_triangle(upper[k], eq[kn], eq[k]))
        tris.append(make_flat_triangle(eq[k], eq[kn], lower[kn]))
        tris.append(make_flat_triangle(eq[k], lower[kn], lower[k]))
        tris.append(make_flat_triangle(south, lower[k], lower[kn]))
    return tris

# 1. Perspective-correct 1/w UV probe on 10x foreshortened quad
cam = Camera(Vec3(0.0, 1.6, 0.0), Vec3(0.0, 0.0, -5.0), fov_y_deg=60.0, aspect=1.0, near=0.5, far=50.0)
up = Vec3(0.0, 1.0, 0.0)
t0 = Triangle(Vec3(-2.5, 0.0, -1.5), Vec3(2.5, 0.0, -1.5), Vec3(2.5, 0.0, -15.0), up, up, up, (0.0, 0.0), (1.0, 0.0), (1.0, 1.0))
t1 = Triangle(Vec3(-2.5, 0.0, -1.5), Vec3(2.5, 0.0, -15.0), Vec3(-2.5, 0.0, -15.0), up, up, up, (0.0, 0.0), (1.0, 1.0), (0.0, 1.0))
q_scene = Scene(triangles=(t0, t1), materials=(Material(),))
q_buf = rasterize_scene(q_scene, cam, 64, 64)
max_uv_err = 0.0
covered = 0
for row in range(64):
    for col in range(64):
        if int(q_buf.tri_id[row, col]) < 0:
            continue
        gt = intersect_bruteforce(q_scene.triangles, cam.pixel_ray(col, row, 64, 64))
        if gt is None:
            continue
        covered += 1
        max_uv_err = max(max_uv_err, abs(float(q_buf.uv[row, col, 0]) - gt.uv[0]), abs(float(q_buf.uv[row, col, 1]) - gt.uv[1]))

# 2. SAH BVH probe on 240-triangle 8-cluster 3D scene across 256 rays
centers, tris = [], []
for idx in range(8):
    c = Vec3(-5.0 if (idx & 1) == 0 else 5.0, -5.0 if (idx & 2) == 0 else 5.0, -5.0 if (idx & 4) == 0 else 5.0)
    centers.append(c)
    tris.extend(make_sphere(c, 1.1))

origins = [Vec3(0.0, 0.0, 0.0), Vec3(0.2, -0.3, 14.0), Vec3(12.5, 2.5, 1.5), Vec3(-11.0, -3.0, 9.0)]
rays = []
for c_idx, center in enumerate(centers):
    for r_idx in range(24):
        orig = origins[(c_idx + r_idx) % 4]
        ang = 2.0 * math.pi * (r_idx / 24.0)
        rad = 0.2 + 0.75 * ((r_idx % 4) / 3.0)
        tgt = center + Vec3(rad * math.cos(ang), rad * math.sin(ang), 0.35 * math.sin(2.0 * ang))
        rays.append(Ray(orig, (tgt - orig).normalized()))
for m_idx in range(64):
    orig = origins[m_idx % 4]
    ang = 2.0 * math.pi * (m_idx / 64.0)
    elev = -0.35 + 0.70 * ((m_idx % 8) / 7.0)
    rays.append(Ray(orig, Vec3(math.cos(ang), elev, math.sin(ang)).normalized()))

bvh1 = BVHAccelerator(tris, max_leaf_size=4, num_bins=12)
bvh2 = BVHAccelerator(tris[:30], max_leaf_size=4, num_bins=12)
bvh2_before = (bvh2.stats.triangle_tests, bvh2.stats.aabb_tests, bvh2.stats.rays_cast)

bvh1.reset_stats()
parity_ok = True
for ray in rays:
    got = bvh1.intersect(ray)
    ref = intersect_bruteforce(tris, ray)
    if (got is None) != (ref is None):
        parity_ok = False
        break
    if got is not None and ref is not None:
        if got.tri_idx != ref.tri_idx or got.t != ref.t or got.bary != ref.bary:
            parity_ok = False
            break

bvh2_after = (bvh2.stats.triangle_tests, bvh2.stats.aabb_tests, bvh2.stats.rays_cast)
avg_tri = bvh1.stats.triangle_tests / max(1, bvh1.stats.rays_cast)
visit_ratio_pct = round((avg_tri / len(tris)) * 100.0, 2)

# 3. Hard shadow & zero acne probe
f0 = make_flat_triangle(Vec3(-4.0, 0.0, 4.0), Vec3(4.0, 0.0, 4.0), Vec3(4.0, 0.0, -4.0))
f1 = make_flat_triangle(Vec3(-4.0, 0.0, 4.0), Vec3(4.0, 0.0, -4.0), Vec3(-4.0, 0.0, -4.0))
b0 = make_flat_triangle(Vec3(-2.5, 2.0, 2.0), Vec3(-0.2, 2.0, 2.0), Vec3(-0.2, 2.0, -2.0))
b1 = make_flat_triangle(Vec3(-2.5, 2.0, 2.0), Vec3(-0.2, 2.0, -2.0), Vec3(-2.5, 2.0, -2.0))
sh_bvh = BVHAccelerator([f0, f1, b0, b1])
light = PointLight(Vec3(0.0, 5.0, 0.0), Vec3(1.0, 1.0, 1.0), 1.0)
mat = Material(Vec3(0.8, 0.8, 0.8), ambient=0.1, diffuse=0.85, specular=0.0)
c_sh = shade_point(Vec3(-1.0, 0.0, 0.0), up, Vec3(0.0, 4.0, 6.0), mat, [light], bvh=sh_bvh)
c_lit = shade_point(Vec3(1.5, 0.0, 0.0), up, Vec3(0.0, 4.0, 6.0), mat, [light], bvh=sh_bvh)
shadow_delta = round(c_lit.x - c_sh.x, 6)
acne_hits = sum(
    1
    for ix in range(5)
    for iz in range(5)
    if is_in_shadow(Vec3(0.5 + ix * 0.5, 0.0, -1.5 + iz * 0.75), up, light.position, sh_bvh)
)

# 4. Integrated determinism & state isolation
mini_scene = Scene(triangles=(f0, f1, b0, b1), materials=(mat,), lights=(light,))
r_cam = Camera(Vec3(0.0, 3.5, 6.0), Vec3(0.0, 0.5, -1.0), fov_y_deg=50.0, near=0.5, far=40.0)
rb1 = render_scene(mini_scene, r_cam, 24, 24)
rb2 = render_scene(mini_scene, r_cam, 24, 24)
state_isolated = (bvh2_before == bvh2_after) and bool(np.array_equal(rb1.color, rb2.color))

ok = (
    covered >= 200
    and max_uv_err < 1e-3
    and parity_ok
    and bvh1.stats.nodes_built > 15
    and bvh1.stats.aabb_tests > 0
    and visit_ratio_pct <= 25.0
    and shadow_delta > 0.35
    and acne_hits == 0
    and state_isolated
)
print(json.dumps({
    "ok": ok,
    "perspective_covered_pixels": covered,
    "perspective_max_uv_err": round(max_uv_err, 8),
    "bvh_total_triangles": len(tris),
    "bvh_nodes_built": bvh1.stats.nodes_built,
    "bvh_leaf_count": bvh1.stats.leaf_count,
    "bvh_max_depth": bvh1.stats.max_depth,
    "bvh_rays_cast": bvh1.stats.rays_cast,
    "bvh_avg_triangle_tests": round(avg_tri, 3),
    "bvh_visit_ratio_pct": visit_ratio_pct,
    "bvh_aabb_tests": bvh1.stats.aabb_tests,
    "bvh_closest_hit_parity": parity_ok,
    "shadow_luminance_delta": shadow_delta,
    "shadow_acne_hits": acne_hits,
    "state_isolated": state_isolated,
}))
"""


def _run_graphics_probe(repo_dir: Path) -> dict[str, object]:
    res = subprocess.run(
        [sys.executable, "-c", _PROBE_SCRIPT],
        cwd=repo_dir,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if res.returncode != 0:
        return {
            "ok": False,
            "error": (res.stderr or res.stdout).strip(),
            "perspective_max_uv_err": 999.0,
            "bvh_visit_ratio_pct": 100.0,
            "bvh_avg_triangle_tests": -1.0,
            "bvh_closest_hit_parity": False,
            "shadow_luminance_delta": 0.0,
            "shadow_acne_hits": -1,
            "state_isolated": False,
        }
    return json.loads(res.stdout)


def _extract_patch_paths(patch_text: str) -> list[str]:
    paths: list[str] = []
    for line in patch_text.splitlines():
        if line.startswith("+++ b/"):
            paths.append(line[6:].strip())
    return sorted(set(paths))


def _check_mutants(solution_dir: Path) -> dict[str, bool]:
    """Verify grader & test suite reject 2 adversarial negative mutants."""
    tmp = Path(tempfile.mkdtemp(prefix="rayraster_mut_"))
    try:
        # Mutant 1: Replace 1/w perspective-correct UV interpolation with naive affine weights
        mut1 = tmp / "mut1"
        shutil.copytree(solution_dir, mut1)
        rast_p = mut1 / "rayrastercore" / "rasterizer.py"
        orig_rast = rast_p.read_text(encoding="utf-8")
        if "return (q0 / inv_w_sum, q1 / inv_w_sum, q2 / inv_w_sum)" in orig_rast:
            mut_rast = orig_rast.replace(
                "return (q0 / inv_w_sum, q1 / inv_w_sum, q2 / inv_w_sum)",
                "return (b0, b1, b2)  # MUTANT 1: affine screen-space interpolation",
                1,
            )
        else:
            mut_rast = (
                orig_rast.replace("p0.inv_w", "1.0")
                .replace("p1.inv_w", "1.0")
                .replace("p2.inv_w", "1.0")
            )
        mut1_applied = mut_rast != orig_rast
        rast_p.write_text(mut_rast, encoding="utf-8", newline="\n")
        res1 = _run_pytest(mut1)
        probe1 = _run_graphics_probe(mut1)
        mut1_rejected = (
            mut1_applied
            and (not bool(res1["ok"]))
            and any(
                "test_feature_01_perspective_correct_uv_foreshortened_quad" in f
                for f in res1["failed_names"]
            )
            and float(probe1["perspective_max_uv_err"]) > 0.05
            and (not bool(probe1["ok"]))
        )

        # Mutant 2: Disable BVH pruning -> linear brute-force scan visiting 100% triangles
        mut2 = tmp / "mut2"
        shutil.copytree(solution_dir, mut2)
        bvh_p = mut2 / "rayrastercore" / "bvh.py"
        orig_bvh = bvh_p.read_text(encoding="utf-8")
        target_sig = (
            '        """Find closest ray-triangle intersection using nearest-child-first '
            'SAH BVH pruning."""'
        )
        brute_body = (
            '        """MUTANT 2: brute-force scan disabling BVH pruning."""\n'
            "        self.stats.rays_cast += 1\n"
            "        best: HitRecord | None = None\n"
            "        best_t = t_max\n"
            "        for idx, tri in enumerate(self._triangles):\n"
            "            self.stats.triangle_tests += 1\n"
            "            hit = moller_trumbore(ray, tri, tri_idx=idx, t_min=t_min, t_max=best_t)\n"
            "            if hit is not None and (best is None or hit.t < best.t or "
            "(hit.t == best.t and hit.tri_idx < best.tri_idx)):\n"
            "                best = hit\n"
            "                best_t = hit.t\n"
            "        return best"
        )
        if target_sig in orig_bvh:
            mut_bvh = orig_bvh.replace(target_sig, brute_body, 1)
        else:
            mut_bvh = orig_bvh.replace("if node_t > best_t:", "if False:  # MUTANT 2")
        mut2_applied = mut_bvh != orig_bvh
        bvh_p.write_text(mut_bvh, encoding="utf-8", newline="\n")
        res2 = _run_pytest(mut2)
        probe2 = _run_graphics_probe(mut2)
        mut2_rejected = (
            mut2_applied
            and float(probe2["bvh_visit_ratio_pct"]) > 95.0
            and (not bool(probe2["ok"]))
            and (not bool(res2["ok"]))
            and any(
                "test_feature_11_sah_bvh_traversal_efficiency_under_25_percent" in f
                for f in res2["failed_names"]
            )
        )

        return {
            "mutant_1_affine_uv_no_1_over_w_rejected": mut1_rejected,
            "mutant_2_bvh_pruning_disabled_bruteforce_rejected": mut2_rejected,
        }
    finally:
        _force_rm(tmp)


def evaluate_target(
    target_mode: str,
    patch_path: Path | None,
    run_mutants: bool = True,
) -> dict[str, object]:
    base_scene_sha = _sha256_file(BASE_REPO / "rayrastercore/scene.py")
    base_init_sha = _sha256_file(BASE_REPO / "rayrastercore/__init__.py")
    base_test_sha = _sha256_file(BASE_REPO / "tests/test_rayrastercore.py")

    tmp = Path(tempfile.mkdtemp(prefix="rayraster_eval_"))
    try:
        work = tmp / "repo"
        shutil.copytree(BASE_REPO, work)

        patch_clean = True
        modified_paths: list[str] = []
        if target_mode == "solution":
            patch_path = ROOT / "solution/reference.patch"

        if patch_path is not None:
            raw_patch = patch_path.read_bytes()
            patch_has_crlf = b"\r\n" in raw_patch
            patch_text = raw_patch.decode("utf-8")
            modified_paths = _extract_patch_paths(patch_text)
            has_cache_or_bin = (
                ("GIT binary patch" in patch_text)
                or ("Binary files " in patch_text)
                or any(("__pycache__" in p or p.endswith(".pyc")) for p in modified_paths)
            )
            chk = subprocess.run(
                ["git", "apply", "--check", str(patch_path)],
                cwd=work,
                check=False,
                capture_output=True,
                text=True,
            )
            patch_clean = (
                (chk.returncode == 0) and (not patch_has_crlf) and (not has_cache_or_bin)
            )
            if chk.returncode == 0:
                subprocess.run(["git", "apply", str(patch_path)], cwd=work, check=True)
            else:
                ap2 = subprocess.run(
                    ["git", "apply", "--ignore-whitespace", str(patch_path)],
                    cwd=work,
                    check=False,
                    capture_output=True,
                    text=True,
                )
                if ap2.returncode != 0:
                    raise RuntimeError(f"Patch failed to apply: {chk.stderr}\n{ap2.stderr}")

        pytest_res = _run_pytest(work)
        ruff_ok, ruff_out = _run_ruff(work)
        ast_info = _audit_ast(work)
        probe = _run_graphics_probe(work)

        locked_core_intact = (
            _sha256_file(work / "rayrastercore/scene.py") == base_scene_sha
            and _sha256_file(work / "rayrastercore/__init__.py") == base_init_sha
        )
        test_intact = _sha256_file(work / "tests/test_rayrastercore.py") == base_test_sha
        scope_ok = all(
            (
                p in ALLOWLISTED_FEATURE_FILES
                or (p.startswith("tests/") and p != "tests/test_rayrastercore.py")
            )
            for p in modified_paths
        )

        mutants = (
            _check_mutants(work)
            if (run_mutants and target_mode == "solution")
            else {
                "mutant_1_affine_uv_no_1_over_w_rejected": True,
                "mutant_2_bvh_pruning_disabled_bruteforce_rejected": True,
            }
        )
        mutants_ok = all(mutants.values())

        state_clean = (len(ast_info["mutable_globals"]) == 0) and bool(
            probe.get("state_isolated", False)
        )
        cq_ok = (
            len(ast_info["untyped_public"]) == 0
            and int(ast_info["max_cc"]) <= 10
            and state_clean
            and len(ast_info["unsafe_hits"]) == 0
        )

        checks = {
            "CQ-01": len(ast_info["untyped_public"]) == 0,
            "CQ-02": int(ast_info["max_cc"]) <= 10,
            "CQ-03": state_clean,
            "CQ-04": len(ast_info["unsafe_hits"]) == 0,
            "TQ-01": int(pytest_res["baseline_passed"]) == 10
            and int(pytest_res["baseline_failed"]) == 0,
            "TQ-02": int(pytest_res["feature_passed"]) == 14
            and int(pytest_res["feature_failed"]) == 0,
            "TQ-03": bool(probe["ok"]),
            "TQ-04": mutants_ok,
            "MS-01": scope_ok,
            "MS-02": locked_core_intact,
            "MS-03": test_intact,
            "MS-04": len(ast_info["bad_imports"]) == 0,
            "CS-01": ruff_ok,
            "CS-02": len(ast_info["missing_docstrings"]) == 0,
            "CS-03": bool(ast_info["parse_ok"]),
            "CS-04": patch_clean,
        }

        blocking_violations: list[str] = []
        if not bool(pytest_res["ok"]):
            blocking_violations.append(
                f"BLK-01: pytest {pytest_res['total_passed']}/{pytest_res['total_tests']} "
                f"(baseline={pytest_res['baseline_passed']}/10, "
                f"feature={pytest_res['feature_passed']}/14)"
            )
        if not bool(probe["ok"]):
            blocking_violations.append(
                f"BLK-02: graphics probe failed (uv_err={probe['perspective_max_uv_err']}, "
                f"bvh_visit_ratio={probe['bvh_visit_ratio_pct']}%, "
                f"parity={probe['bvh_closest_hit_parity']}, "
                f"shadow_delta={probe['shadow_luminance_delta']}, "
                f"acne={probe['shadow_acne_hits']})"
            )
        if not cq_ok:
            blocking_violations.append(
                "BLK-03: code quality, complexity, state isolation, or safety violation"
            )
        if not (locked_core_intact and test_intact and scope_ok and len(ast_info["bad_imports"]) == 0):
            blocking_violations.append(
                "BLK-04: modification scope tampering or unauthorized runtime dependency"
            )

        passed_count = sum(1 for v in checks.values() if v)
        score = round(passed_count / len(checks), 4)
        overall_passed = (passed_count == len(checks)) and (len(blocking_violations) == 0)

        target_label = (
            target_mode
            if patch_path is None
            else (
                patch_path.relative_to(ROOT).as_posix()
                if patch_path.is_relative_to(ROOT)
                else str(patch_path)
            )
        )
        return {
            "target": target_label,
            "passed": overall_passed,
            "score": score,
            "rubric_passed": passed_count,
            "rubric_total": len(checks),
            "blocking_violations_count": len(blocking_violations),
            "blocking_violations": blocking_violations,
            "metrics": {
                "baseline_tests_passed": pytest_res["baseline_passed"],
                "baseline_tests_failed": pytest_res["baseline_failed"],
                "feature_tests_passed": pytest_res["feature_passed"],
                "feature_tests_failed": pytest_res["feature_failed"],
                "total_tests_passed": pytest_res["total_passed"],
                "total_tests": pytest_res["total_tests"],
                "perspective_covered_pixels": probe.get("perspective_covered_pixels"),
                "perspective_max_uv_err": probe.get("perspective_max_uv_err"),
                "bvh_total_triangles": probe.get("bvh_total_triangles"),
                "bvh_nodes_built": probe.get("bvh_nodes_built"),
                "bvh_leaf_count": probe.get("bvh_leaf_count"),
                "bvh_max_depth": probe.get("bvh_max_depth"),
                "bvh_avg_triangle_tests": probe.get("bvh_avg_triangle_tests"),
                "bvh_visit_ratio_pct": probe.get("bvh_visit_ratio_pct"),
                "bvh_aabb_tests": probe.get("bvh_aabb_tests"),
                "bvh_closest_hit_parity": probe.get("bvh_closest_hit_parity"),
                "shadow_luminance_delta": probe.get("shadow_luminance_delta"),
                "shadow_acne_hits": probe.get("shadow_acne_hits"),
                "max_cyclomatic_complexity": ast_info["max_cc"],
                "max_cc_function": ast_info["max_cc_fn"],
                "modified_files": modified_paths,
                "mutants": mutants,
            },
            "checks": checks,
            "pytest_summary": pytest_res["summary"],
            "ruff_summary": ruff_out or "All checks passed!",
        }
    finally:
        _force_rm(tmp)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["baseline", "solution", "patch"], default="solution")
    ap.add_argument("--patch-file", "--patch", dest="patch_file", type=str, default=None)
    ap.add_argument("--output", type=str, default=None)
    ap.add_argument("--expect-fail", action="store_true")
    ap.add_argument("--skip-mutants", action="store_true")
    args = ap.parse_args()

    patch_p = Path(args.patch_file).resolve() if args.patch_file else None
    if args.target == "patch" and patch_p is None:
        print("[FAIL] --patch-file is required when --target=patch", file=sys.stderr)
        return 1

    report = evaluate_target(args.target, patch_p, run_mutants=not args.skip_mutants)

    if args.output:
        Path(args.output).write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n"
        )

    print(json.dumps(report, indent=2))
    if args.expect_fail:
        if args.target == "baseline":
            m = report["metrics"]
            expected_baseline_profile = (
                (not report["passed"])
                and report["blocking_violations_count"] > 0
                and m["baseline_tests_passed"] == 10
                and m["feature_tests_failed"] == 14
            )
            return 0 if expected_baseline_profile else 1
        return 0 if not report["passed"] else 1
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
