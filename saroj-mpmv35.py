"""
MPM Cloth Simulation v35 - Maximum Edge Constraints

Aggressive constraint enforcement:
1. 20 Jacobi iterations (was 10)
2. Higher over-relaxation (1.8)
3. No velocity damping (let constraints fully correct)
"""

import taichi as ti
import numpy as np
import trimesh
import os
import sys
import time
from scipy.spatial import cKDTree
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))
from smplx_running import SMPLXRunning

ti.init(arch=ti.cuda, default_fp=ti.f32, random_seed=42)

# ============== Parameters ==============
GRID_RES = 200
MAX_PARTICLES = 10000
MAX_EDGES = 30000
DT = 0.04 / 400
SUBSTEPS = 400

# Material
YOUNG_MODULUS = 50.0
POISSON_RATIO = 0.3
SHEAR_STIFFNESS = 60.0
NORMAL_STIFFNESS = 60.0
DENSITY = 0.5

# Edge constraints (PBD-style) - MAXIMUM STRENGTH
EDGE_CONSTRAINT_ITERS = 20   # Many iterations (was 10)
EDGE_OVER_RELAX = 1.8        # High over-relaxation
EDGE_DAMPING = 1.0           # No damping (was 0.9)
MAX_STRETCH = 1.15           # Tight stretch limit
MIN_STRETCH = 0.85           # Tight compression limit

GRAVITY = ti.Vector([0.0, -9.8, 0.0])
FRICTION = 0.4

# Collision
COLLISION_MARGIN = 0.018
SDF_GRID_RES = 128

# ============== Particle Fields ==============
x = ti.Vector.field(3, dtype=ti.f32, shape=MAX_PARTICLES)
v = ti.Vector.field(3, dtype=ti.f32, shape=MAX_PARTICLES)
C = ti.Matrix.field(3, 3, dtype=ti.f32, shape=MAX_PARTICLES)
F = ti.Matrix.field(3, 3, dtype=ti.f32, shape=MAX_PARTICLES)
p_mass = ti.field(dtype=ti.f32, shape=MAX_PARTICLES)
p_vol = ti.field(dtype=ti.f32, shape=MAX_PARTICLES)
n_particles = ti.field(dtype=ti.i32, shape=())

# Inverse mass for constraint solving
inv_mass = ti.field(dtype=ti.f32, shape=MAX_PARTICLES)

# Correction accumulator (for Jacobi iteration)
x_correction = ti.Vector.field(3, dtype=ti.f32, shape=MAX_PARTICLES)
correction_count = ti.field(dtype=ti.f32, shape=MAX_PARTICLES)

# ============== Edge Constraint Fields ==============
edge_p1 = ti.field(dtype=ti.i32, shape=MAX_EDGES)
edge_p2 = ti.field(dtype=ti.i32, shape=MAX_EDGES)
edge_rest_len = ti.field(dtype=ti.f32, shape=MAX_EDGES)
n_edges = ti.field(dtype=ti.i32, shape=())

# ============== MPM Grid ==============
grid_v = ti.Vector.field(3, dtype=ti.f32, shape=(GRID_RES, GRID_RES, GRID_RES))
grid_m = ti.field(dtype=ti.f32, shape=(GRID_RES, GRID_RES, GRID_RES))

# ============== SDF Grid (GPU) ==============
sdf_grid = ti.field(dtype=ti.f32, shape=(SDF_GRID_RES, SDF_GRID_RES, SDF_GRID_RES))
sdf_grad = ti.Vector.field(3, dtype=ti.f32, shape=(SDF_GRID_RES, SDF_GRID_RES, SDF_GRID_RES))
sdf_origin = ti.Vector.field(3, dtype=ti.f32, shape=())
sdf_dx = ti.field(dtype=ti.f32, shape=())
sdf_inv_dx = ti.field(dtype=ti.f32, shape=())

# ============== Body Mesh (GPU) ==============
MAX_BODY_VERTS = 10500
body_verts = ti.Vector.field(3, dtype=ti.f32, shape=MAX_BODY_VERTS)
body_vert_normals = ti.Vector.field(3, dtype=ti.f32, shape=MAX_BODY_VERTS)
body_vertex_velocities = ti.Vector.field(3, dtype=ti.f32, shape=MAX_BODY_VERTS)
n_body_verts = ti.field(dtype=ti.i32, shape=())

# ============== Collision Grid ==============
grid_collider_v = ti.Vector.field(3, dtype=ti.f32, shape=(GRID_RES, GRID_RES, GRID_RES))
grid_collider_n = ti.Vector.field(3, dtype=ti.f32, shape=(GRID_RES, GRID_RES, GRID_RES))
grid_collider_w = ti.field(dtype=ti.f32, shape=(GRID_RES, GRID_RES, GRID_RES))

MAX_BODY_FACES = 25000
body_face_centers = ti.Vector.field(3, dtype=ti.f32, shape=MAX_BODY_FACES)
body_face_normals = ti.Vector.field(3, dtype=ti.f32, shape=MAX_BODY_FACES)
body_face_velocities = ti.Vector.field(3, dtype=ti.f32, shape=MAX_BODY_FACES)
n_body_faces = ti.field(dtype=ti.i32, shape=())

# ============== Attachment ==============
attachment_body_idx = ti.field(dtype=ti.i32, shape=MAX_PARTICLES)
attachment_offset = ti.Vector.field(3, dtype=ti.f32, shape=MAX_PARTICLES)
attachment_weight = ti.field(dtype=ti.f32, shape=MAX_PARTICLES)

# ============== Grid Parameters ==============
dx = ti.field(dtype=ti.f32, shape=())
inv_dx = ti.field(dtype=ti.f32, shape=())
origin = ti.Vector.field(3, dtype=ti.f32, shape=())

cloth_faces_np = None


# ============== GPU SDF Computation ==============
@ti.kernel
def compute_sdf_gpu():
    for i, j, k in sdf_grid:
        pos = sdf_origin[None] + ti.Vector([float(i), float(j), float(k)]) * sdf_dx[None]
        min_dist_sq = 1e10
        nearest_idx = 0
        for vi in range(n_body_verts[None]):
            diff = pos - body_verts[vi]
            dist_sq = diff.dot(diff)
            if dist_sq < min_dist_sq:
                min_dist_sq = dist_sq
                nearest_idx = vi
        min_dist = ti.sqrt(min_dist_sq)
        to_point = pos - body_verts[nearest_idx]
        normal = body_vert_normals[nearest_idx]
        sign = 1.0
        if to_point.dot(normal) < 0:
            sign = -1.0
        sdf_grid[i, j, k] = sign * min_dist


@ti.kernel
def compute_sdf_gradients():
    for i, j, k in sdf_grad:
        grad = ti.Vector.zero(ti.f32, 3)
        if i > 0 and i < SDF_GRID_RES - 1:
            grad[0] = (sdf_grid[i + 1, j, k] - sdf_grid[i - 1, j, k]) / (2.0 * sdf_dx[None])
        elif i == 0:
            grad[0] = (sdf_grid[i + 1, j, k] - sdf_grid[i, j, k]) / sdf_dx[None]
        else:
            grad[0] = (sdf_grid[i, j, k] - sdf_grid[i - 1, j, k]) / sdf_dx[None]
        if j > 0 and j < SDF_GRID_RES - 1:
            grad[1] = (sdf_grid[i, j + 1, k] - sdf_grid[i, j - 1, k]) / (2.0 * sdf_dx[None])
        elif j == 0:
            grad[1] = (sdf_grid[i, j + 1, k] - sdf_grid[i, j, k]) / sdf_dx[None]
        else:
            grad[1] = (sdf_grid[i, j, k] - sdf_grid[i, j - 1, k]) / sdf_dx[None]
        if k > 0 and k < SDF_GRID_RES - 1:
            grad[2] = (sdf_grid[i, j, k + 1] - sdf_grid[i, j, k - 1]) / (2.0 * sdf_dx[None])
        elif k == 0:
            grad[2] = (sdf_grid[i, j, k + 1] - sdf_grid[i, j, k]) / sdf_dx[None]
        else:
            grad[2] = (sdf_grid[i, j, k] - sdf_grid[i, j, k - 1]) / sdf_dx[None]
        sdf_grad[i, j, k] = grad


def compute_vertex_normals(vertices, faces):
    n_verts = len(vertices)
    vertex_normals = np.zeros((n_verts, 3), dtype=np.float32)
    for face in faces:
        v0, v1, v2 = vertices[face[0]], vertices[face[1]], vertices[face[2]]
        e0 = v1 - v0
        e1 = v2 - v0
        face_normal = np.cross(e0, e1)
        n_len = np.linalg.norm(face_normal)
        if n_len > 1e-10:
            face_normal /= n_len
        vertex_normals[face[0]] += face_normal
        vertex_normals[face[1]] += face_normal
        vertex_normals[face[2]] += face_normal
    norms = np.linalg.norm(vertex_normals, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-10)
    vertex_normals /= norms
    return vertex_normals


def build_sdf_gpu(vertices, faces):
    print("    Building SDF on GPU...", end=" ", flush=True)
    t0 = time.time()
    bbox_min = vertices.min(axis=0) - 0.3
    bbox_max = vertices.max(axis=0) + 0.3
    extent = bbox_max - bbox_min
    sdf_origin[None] = ti.Vector(bbox_min.tolist())
    sdf_dx[None] = extent.max() / SDF_GRID_RES
    sdf_inv_dx[None] = SDF_GRID_RES / extent.max()
    n_verts = len(vertices)
    n_body_verts[None] = n_verts
    verts_padded = np.zeros((MAX_BODY_VERTS, 3), dtype=np.float32)
    verts_padded[:n_verts] = vertices
    body_verts.from_numpy(verts_padded)
    vertex_normals = compute_vertex_normals(vertices, faces)
    normals_padded = np.zeros((MAX_BODY_VERTS, 3), dtype=np.float32)
    normals_padded[:n_verts] = vertex_normals
    body_vert_normals.from_numpy(normals_padded)
    compute_sdf_gpu()
    ti.sync()
    compute_sdf_gradients()
    ti.sync()
    print(f"done ({time.time()-t0:.2f}s)", flush=True)


# ============== MPM Kernels ==============
@ti.func
def qr_decomposition_3x3(A: ti.types.matrix(3, 3, ti.f32)):
    a1 = ti.Vector([A[0, 0], A[1, 0], A[2, 0]])
    a2 = ti.Vector([A[0, 1], A[1, 1], A[2, 1]])
    a3 = ti.Vector([A[0, 2], A[1, 2], A[2, 2]])
    u1 = a1
    e1 = u1 / ti.max(u1.norm(), 1e-10)
    u2 = a2 - a2.dot(e1) * e1
    e2 = u2 / ti.max(u2.norm(), 1e-10)
    u3 = a3 - a3.dot(e1) * e1 - a3.dot(e2) * e2
    e3 = u3 / ti.max(u3.norm(), 1e-10)
    Q = ti.Matrix([[e1[0], e2[0], e3[0]], [e1[1], e2[1], e3[1]], [e1[2], e2[2], e3[2]]])
    R = Q.transpose() @ A
    return Q, R


@ti.func
def compute_anisotropic_stress(F_local: ti.types.matrix(3, 3, ti.f32)):
    Q, R = qr_decomposition_3x3(F_local)
    R11, R12, R22 = R[0, 0], R[0, 1], R[1, 1]
    R13, R23, R33 = R[0, 2], R[1, 2], R[2, 2]
    dPsi_dR = ti.Matrix.zero(ti.f32, 3, 3)
    if R33 <= 1.0:
        dPsi_dR[2, 2] = -NORMAL_STIFFNESS * (1.0 - R33) ** 2
    dPsi_dR[0, 2] = SHEAR_STIFFNESS * R13
    dPsi_dR[1, 2] = SHEAR_STIFFNESS * R23
    mu = YOUNG_MODULUS / (2.0 * (1.0 + POISSON_RATIO))
    lam = YOUNG_MODULUS * POISSON_RATIO / ((1.0 + POISSON_RATIO) * (1.0 - 2.0 * POISSON_RATIO))
    J_2d = R11 * R22
    dPsi_dR[0, 0] = 2.0 * mu * (R11 - 1.0) + lam * (J_2d - 1.0) * R22
    dPsi_dR[1, 1] = 2.0 * mu * (R22 - 1.0) + lam * (J_2d - 1.0) * R11
    dPsi_dR[0, 1] = mu * R12
    P = Q @ dPsi_dR
    J = ti.max(ti.abs(F_local.determinant()), 1e-6)
    sigma = (1.0 / J) * P @ F_local.transpose()
    return sigma


@ti.func
def trilinear_interp_sdf(pos: ti.types.vector(3, ti.f32)) -> ti.f32:
    grid_pos = (pos - sdf_origin[None]) * sdf_inv_dx[None]
    base = ti.cast(grid_pos, ti.i32)
    frac = grid_pos - ti.cast(base, ti.f32)
    base = ti.max(ti.min(base, SDF_GRID_RES - 2), 0)
    result = 0.0
    for di in ti.static(range(2)):
        for dj in ti.static(range(2)):
            for dk in ti.static(range(2)):
                idx = base + ti.Vector([di, dj, dk])
                w = (1.0 - frac[0] if di == 0 else frac[0]) * \
                    (1.0 - frac[1] if dj == 0 else frac[1]) * \
                    (1.0 - frac[2] if dk == 0 else frac[2])
                result += w * sdf_grid[idx]
    return result


@ti.func
def trilinear_interp_grad(pos: ti.types.vector(3, ti.f32)) -> ti.types.vector(3, ti.f32):
    grid_pos = (pos - sdf_origin[None]) * sdf_inv_dx[None]
    base = ti.cast(grid_pos, ti.i32)
    frac = grid_pos - ti.cast(base, ti.f32)
    base = ti.max(ti.min(base, SDF_GRID_RES - 2), 0)
    result = ti.Vector.zero(ti.f32, 3)
    for di in ti.static(range(2)):
        for dj in ti.static(range(2)):
            for dk in ti.static(range(2)):
                idx = base + ti.Vector([di, dj, dk])
                w = (1.0 - frac[0] if di == 0 else frac[0]) * \
                    (1.0 - frac[1] if dj == 0 else frac[1]) * \
                    (1.0 - frac[2] if dk == 0 else frac[2])
                result += w * sdf_grad[idx]
    return result


@ti.kernel
def p2g():
    for i, j, k in grid_m:
        grid_v[i, j, k] = ti.Vector.zero(ti.f32, 3)
        grid_m[i, j, k] = 0.0
    for p in range(n_particles[None]):
        Xp = (x[p] - origin[None]) * inv_dx[None]
        base = ti.cast(Xp - 0.5, ti.i32)
        fx = Xp - ti.cast(base, ti.f32)
        w = [0.5 * (1.5 - fx)**2, 0.75 - (fx - 1)**2, 0.5 * (fx - 0.5)**2]
        stress = compute_anisotropic_stress(F[p])
        stress_term = -p_vol[p] * stress
        for i, j, k in ti.static(ti.ndrange(3, 3, 3)):
            offset = ti.Vector([i, j, k])
            idx = base + offset
            if 0 <= idx[0] < GRID_RES and 0 <= idx[1] < GRID_RES and 0 <= idx[2] < GRID_RES:
                weight = w[i][0] * w[j][1] * w[k][2]
                dpos = (ti.cast(offset, ti.f32) - fx) * dx[None]
                momentum = weight * p_mass[p] * (v[p] + C[p] @ dpos)
                affine_force = stress_term @ dpos
                grid_v[idx] += momentum + DT * weight * affine_force
                grid_m[idx] += weight * p_mass[p]


@ti.kernel
def grid_op():
    for i, j, k in grid_m:
        if grid_m[i, j, k] > 1e-10:
            grid_v[i, j, k] /= grid_m[i, j, k]
            grid_v[i, j, k] += DT * GRAVITY
            grid_v[i, j, k] *= 0.999
            bound = 3
            if j < bound and grid_v[i, j, k][1] < 0:
                grid_v[i, j, k][1] = 0
            if j > GRID_RES - bound and grid_v[i, j, k][1] > 0:
                grid_v[i, j, k][1] = 0
            if i < bound and grid_v[i, j, k][0] < 0:
                grid_v[i, j, k][0] = 0
            if i > GRID_RES - bound and grid_v[i, j, k][0] > 0:
                grid_v[i, j, k][0] = 0
            if k < bound and grid_v[i, j, k][2] < 0:
                grid_v[i, j, k][2] = 0
            if k > GRID_RES - bound and grid_v[i, j, k][2] > 0:
                grid_v[i, j, k][2] = 0
            if grid_collider_w[i, j, k] > 0:
                v_c = grid_collider_v[i, j, k] / grid_collider_w[i, j, k]
                n_c = grid_collider_n[i, j, k]
                n_len = n_c.norm()
                if n_len > 1e-6:
                    n_c = n_c / n_len
                    v_rel = grid_v[i, j, k] - v_c
                    v_n = v_rel.dot(n_c)
                    if v_n < 0:
                        v_t = v_rel - v_n * n_c
                        v_t_norm = v_t.norm()
                        if v_t_norm > 1e-6:
                            friction_mag = ti.min(FRICTION * ti.abs(v_n), v_t_norm)
                            v_t = v_t * (1.0 - friction_mag / v_t_norm)
                        grid_v[i, j, k] = v_c + v_t


@ti.kernel
def g2p():
    for p in range(n_particles[None]):
        Xp = (x[p] - origin[None]) * inv_dx[None]
        base = ti.cast(Xp - 0.5, ti.i32)
        fx = Xp - ti.cast(base, ti.f32)
        w = [0.5 * (1.5 - fx)**2, 0.75 - (fx - 1)**2, 0.5 * (fx - 0.5)**2]
        new_v = ti.Vector.zero(ti.f32, 3)
        new_C = ti.Matrix.zero(ti.f32, 3, 3)
        for i, j, k in ti.static(ti.ndrange(3, 3, 3)):
            offset = ti.Vector([i, j, k])
            idx = base + offset
            if 0 <= idx[0] < GRID_RES and 0 <= idx[1] < GRID_RES and 0 <= idx[2] < GRID_RES:
                weight = w[i][0] * w[j][1] * w[k][2]
                g_v = grid_v[idx]
                dpos = ti.cast(offset, ti.f32) - fx
                new_v += weight * g_v
                new_C += 4.0 * inv_dx[None] * weight * g_v.outer_product(dpos)
        v[p] = new_v
        C[p] = new_C
        x[p] += DT * new_v
        F[p] = (ti.Matrix.identity(ti.f32, 3) + DT * new_C) @ F[p]
        U, sig, V = ti.svd(F[p])
        sig_clamped = ti.Vector([
            ti.max(0.3, ti.min(sig[0, 0], 2.5)),
            ti.max(0.3, ti.min(sig[1, 1], 2.5)),
            ti.max(0.3, ti.min(sig[2, 2], 2.5))
        ])
        F[p] = U @ ti.Matrix([[sig_clamped[0], 0, 0], [0, sig_clamped[1], 0], [0, 0, sig_clamped[2]]]) @ V.transpose()


@ti.kernel
def clear_corrections():
    """Clear correction buffers before Jacobi iteration."""
    for p in range(n_particles[None]):
        x_correction[p] = ti.Vector.zero(ti.f32, 3)
        correction_count[p] = 0.0


@ti.kernel
def accumulate_edge_corrections():
    """
    Jacobi-style: Accumulate corrections using atomics.
    Each edge contributes to both endpoints.
    """
    for e in range(n_edges[None]):
        p1 = edge_p1[e]
        p2 = edge_p2[e]
        rest_len = edge_rest_len[e]

        diff = x[p1] - x[p2]
        curr_len = diff.norm()

        if curr_len > 1e-8:
            ratio = curr_len / rest_len

            # Compute target length (clamped)
            target_len = rest_len
            if ratio > MAX_STRETCH:
                target_len = rest_len * MAX_STRETCH
            elif ratio < MIN_STRETCH:
                target_len = rest_len * MIN_STRETCH

            # Only correct if needed
            if ti.abs(curr_len - target_len) > 1e-8:
                correction = (curr_len - target_len) / curr_len
                delta = 0.5 * correction * diff

                w1 = inv_mass[p1]
                w2 = inv_mass[p2]
                w_sum = w1 + w2

                if w_sum > 1e-8:
                    c1 = -(w1 / w_sum) * 2.0 * delta
                    c2 = (w2 / w_sum) * 2.0 * delta

                    # Accumulate using atomics
                    ti.atomic_add(x_correction[p1], c1)
                    ti.atomic_add(x_correction[p2], c2)
                    ti.atomic_add(correction_count[p1], 1.0)
                    ti.atomic_add(correction_count[p2], 1.0)


@ti.kernel
def apply_accumulated_corrections():
    """Apply averaged corrections from all edges with over-relaxation."""
    for p in range(n_particles[None]):
        if correction_count[p] > 0.5:
            # Apply with over-relaxation for faster convergence
            correction = x_correction[p] / correction_count[p]
            x[p] += EDGE_OVER_RELAX * correction
            # Damp velocity component along correction direction
            v[p] *= EDGE_DAMPING


@ti.kernel
def apply_sdf_collision():
    for p in range(n_particles[None]):
        if attachment_weight[p] > 0.8:
            continue
        sdf_val = trilinear_interp_sdf(x[p])
        if sdf_val < COLLISION_MARGIN:
            grad = trilinear_interp_grad(x[p])
            grad_norm = grad.norm()
            if grad_norm > 1e-6:
                normal = grad / grad_norm
                push_dist = COLLISION_MARGIN - sdf_val
                x[p] += normal * push_dist
                v_n = v[p].dot(normal)
                if v_n < 0:
                    v_t = v[p] - v_n * normal
                    v_t_norm = v_t.norm()
                    if v_t_norm > 1e-6:
                        friction_mag = ti.min(FRICTION * ti.abs(v_n), v_t_norm)
                        v_t = v_t * (1.0 - friction_mag / v_t_norm)
                    v[p] = v_t


@ti.kernel
def apply_kinematic_attachment():
    for p in range(n_particles[None]):
        if attachment_body_idx[p] >= 0:
            target = body_verts[attachment_body_idx[p]] + attachment_offset[p]
            w = attachment_weight[p]
            if w > 0.8:
                x[p] = target
                v[p] = body_vertex_velocities[attachment_body_idx[p]]
                F[p] = ti.Matrix.identity(ti.f32, 3)
            elif w > 0.0:
                x[p] = x[p] * (1.0 - w) + target * w
                v[p] = v[p] * (1.0 - w) + body_vertex_velocities[attachment_body_idx[p]] * w


@ti.kernel
def clear_collision_grid():
    for i, j, k in grid_collider_w:
        grid_collider_v[i, j, k] = ti.Vector.zero(ti.f32, 3)
        grid_collider_n[i, j, k] = ti.Vector.zero(ti.f32, 3)
        grid_collider_w[i, j, k] = 0.0


@ti.kernel
def mesh_to_grid_collision():
    for f in range(n_body_faces[None]):
        xf = body_face_centers[f]
        vf = body_face_velocities[f]
        nf = body_face_normals[f]
        Xf = (xf - origin[None]) * inv_dx[None]
        base = ti.cast(Xf - 0.5, ti.i32)
        fx = Xf - ti.cast(base, ti.f32)
        w = [0.5 * (1.5 - fx)**2, 0.75 - (fx - 1)**2, 0.5 * (fx - 0.5)**2]
        for i, j, k in ti.static(ti.ndrange(3, 3, 3)):
            offset = ti.Vector([i, j, k])
            idx = base + offset
            if 0 <= idx[0] < GRID_RES and 0 <= idx[1] < GRID_RES and 0 <= idx[2] < GRID_RES:
                weight = w[i][0] * w[j][1] * w[k][2]
                ti.atomic_add(grid_collider_v[idx], weight * vf)
                ti.atomic_add(grid_collider_n[idx], weight * nf)
                ti.atomic_add(grid_collider_w[idx], weight)


@ti.kernel
def get_stats() -> ti.types.vector(5, ti.f32):
    max_v = 0.0
    min_y = 1e10
    max_y = -1e10
    avg_y = 0.0
    max_F = 0.0
    for p in range(n_particles[None]):
        vel = v[p].norm()
        ti.atomic_max(max_v, vel)
        ti.atomic_min(min_y, x[p][1])
        ti.atomic_max(max_y, x[p][1])
        avg_y += x[p][1]
        F_norm = F[p].norm()
        ti.atomic_max(max_F, F_norm)
    np_val = float(n_particles[None])
    return ti.Vector([max_v, min_y, max_y, avg_y / np_val, max_F])


@ti.kernel
def get_edge_stats() -> ti.types.vector(4, ti.f32):
    max_stretch = 0.0
    min_stretch = 1e10
    total_stretch = 0.0
    n_violated = 0.0
    for e in range(n_edges[None]):
        p1 = edge_p1[e]
        p2 = edge_p2[e]
        rest_len = edge_rest_len[e]
        diff = x[p1] - x[p2]
        curr_len = diff.norm()
        ratio = curr_len / rest_len
        ti.atomic_max(max_stretch, ratio)
        ti.atomic_min(min_stretch, ratio)
        total_stretch += ratio
        if ratio > MAX_STRETCH or ratio < MIN_STRETCH:
            n_violated += 1.0
    avg_stretch = total_stretch / float(n_edges[None])
    return ti.Vector([max_stretch, min_stretch, avg_stretch, n_violated])


# ============== Helper Functions ==============
def find_boundary_vertices(faces, n_vertices):
    edge_count = defaultdict(int)
    for face in faces:
        edges = [tuple(sorted([face[0], face[1]])), tuple(sorted([face[1], face[2]])), tuple(sorted([face[2], face[0]]))]
        for edge in edges:
            edge_count[edge] += 1
    boundary_edges = [e for e, count in edge_count.items() if count == 1]
    boundary_verts = set()
    for e in boundary_edges:
        boundary_verts.add(e[0])
        boundary_verts.add(e[1])
    return boundary_verts, boundary_edges


def push_cloth_outside_body(cloth_positions, body_vertices, body_faces, margin=0.02):
    print("    Pushing cloth outside body...", end=" ", flush=True)
    body_mesh = trimesh.Trimesh(vertices=body_vertices, faces=body_faces)
    closest_pts, distances, face_ids = body_mesh.nearest.on_surface(cloth_positions)
    face_normals = body_mesh.face_normals[face_ids]
    to_point = cloth_positions - closest_pts
    dots = np.sum(to_point * face_normals, axis=1)
    signs = np.sign(dots)
    signs[signs == 0] = 1
    signed_dists = distances * signs
    inside_mask = signed_dists < margin
    n_inside = inside_mask.sum()
    if n_inside > 0:
        normals = face_normals[inside_mask]
        push_dists = margin - signed_dists[inside_mask]
        cloth_positions[inside_mask] += normals * push_dists[:, np.newaxis]
    print(f"done ({n_inside} vertices pushed)", flush=True)
    return cloth_positions


def compute_face_data(vertices, faces, prev_vertices=None, frame_dt=1.0/30.0):
    n_faces = len(faces)
    centers = np.zeros((n_faces, 3), dtype=np.float32)
    normals = np.zeros((n_faces, 3), dtype=np.float32)
    velocities = np.zeros((n_faces, 3), dtype=np.float32)
    for i, face in enumerate(faces):
        v0, v1, v2 = vertices[face[0]], vertices[face[1]], vertices[face[2]]
        center = (v0 + v1 + v2) / 3.0
        centers[i] = center
        e0, e1 = v1 - v0, v2 - v0
        normal = np.cross(e0, e1)
        n_len = np.linalg.norm(normal)
        if n_len > 1e-10:
            normal = normal / n_len
        normals[i] = normal
        if prev_vertices is not None:
            pv0, pv1, pv2 = prev_vertices[face[0]], prev_vertices[face[1]], prev_vertices[face[2]]
            prev_center = (pv0 + pv1 + pv2) / 3.0
            velocities[i] = (center - prev_center) / frame_dt
    return centers, normals, velocities


def update_body_collision(vertices, faces, prev_vertices=None, frame_dt=1.0/30.0):
    n_verts = len(vertices)
    verts_padded = np.zeros((MAX_BODY_VERTS, 3), dtype=np.float32)
    verts_padded[:n_verts] = vertices
    body_verts.from_numpy(verts_padded)
    centers, normals, velocities = compute_face_data(vertices, faces, prev_vertices, frame_dt)
    n_faces = len(faces)
    n_body_faces[None] = n_faces
    centers_padded = np.zeros((MAX_BODY_FACES, 3), dtype=np.float32)
    normals_padded = np.zeros((MAX_BODY_FACES, 3), dtype=np.float32)
    velocities_padded = np.zeros((MAX_BODY_FACES, 3), dtype=np.float32)
    centers_padded[:n_faces] = centers
    normals_padded[:n_faces] = normals
    velocities_padded[:n_faces] = velocities
    body_face_centers.from_numpy(centers_padded)
    body_face_normals.from_numpy(normals_padded)
    body_face_velocities.from_numpy(velocities_padded)


def update_body_velocities(vertices, prev_vertices, frame_dt=1.0/30.0):
    n_verts = len(vertices)
    vel_padded = np.zeros((MAX_BODY_VERTS, 3), dtype=np.float32)
    if prev_vertices is not None:
        velocities = (vertices - prev_vertices) / frame_dt
        vel_padded[:n_verts] = velocities
    body_vertex_velocities.from_numpy(vel_padded)


def setup_edges(faces, positions):
    edge_set = set()
    for face in faces:
        e1 = tuple(sorted([face[0], face[1]]))
        e2 = tuple(sorted([face[1], face[2]]))
        e3 = tuple(sorted([face[2], face[0]]))
        edge_set.add(e1)
        edge_set.add(e2)
        edge_set.add(e3)

    edges = list(edge_set)
    n_e = len(edges)
    print(f"    Edges: {n_e}", flush=True)

    p1_arr = np.zeros(MAX_EDGES, dtype=np.int32)
    p2_arr = np.zeros(MAX_EDGES, dtype=np.int32)
    rest_len_arr = np.zeros(MAX_EDGES, dtype=np.float32)

    for i, (a, b) in enumerate(edges):
        p1_arr[i] = a
        p2_arr[i] = b
        rest_len_arr[i] = np.linalg.norm(positions[a] - positions[b])

    n_edges[None] = n_e
    edge_p1.from_numpy(p1_arr)
    edge_p2.from_numpy(p2_arr)
    edge_rest_len.from_numpy(rest_len_arr)

    valid_lens = rest_len_arr[:n_e]
    print(f"    Edge lengths: min={valid_lens.min()*100:.2f}cm, "
          f"max={valid_lens.max()*100:.2f}cm, "
          f"mean={valid_lens.mean()*100:.2f}cm", flush=True)

    return n_e


def setup_soft_attachment(cloth_positions, cloth_faces, body_vertices):
    boundary_verts, _ = find_boundary_vertices(cloth_faces, len(cloth_positions))
    print(f"    Found {len(boundary_verts)} boundary vertices", flush=True)

    body_tree = cKDTree(body_vertices)
    n_part = len(cloth_positions)

    cloth_y_min = cloth_positions[:, 1].min()
    cloth_y_max = cloth_positions[:, 1].max()
    cloth_y_range = cloth_y_max - cloth_y_min

    COLLAR_Y = cloth_y_max - 0.10 * cloth_y_range
    UPPER_Y = cloth_y_max - 0.40 * cloth_y_range
    HEM_Y = cloth_y_min + 0.15 * cloth_y_range

    print(f"    Cloth Y range: [{cloth_y_min:.3f}, {cloth_y_max:.3f}]", flush=True)

    attach_idx = np.full(MAX_PARTICLES, -1, dtype=np.int32)
    attach_offset = np.zeros((MAX_PARTICLES, 3), dtype=np.float32)
    attach_weight = np.zeros(MAX_PARTICLES, dtype=np.float32)
    inv_mass_arr = np.ones(MAX_PARTICLES, dtype=np.float32)

    BOUNDARY_RADIUS = 0.06
    n_kinematic = 0
    n_attached = 0
    n_free = 0

    for p in range(n_part):
        dist_body, idx_body = body_tree.query(cloth_positions[p])
        attach_idx[p] = idx_body
        attach_offset[p] = cloth_positions[p] - body_vertices[idx_body]

        y_pos = cloth_positions[p][1]
        is_boundary = p in boundary_verts
        is_collar = y_pos > COLLAR_Y
        is_hem_region = y_pos < HEM_Y

        if is_boundary and is_collar and dist_body < BOUNDARY_RADIUS:
            attach_weight[p] = 1.0
            inv_mass_arr[p] = 0.0
            n_kinematic += 1
        elif is_collar:
            t = (cloth_y_max - y_pos) / (0.10 * cloth_y_range)
            attach_weight[p] = 0.4 * (1.0 - t) + 0.15
            n_attached += 1
        elif y_pos > UPPER_Y:
            attach_weight[p] = 0.08
            n_attached += 1
        elif is_hem_region:
            attach_weight[p] = 0.0
            n_free += 1
        else:
            attach_weight[p] = 0.03
            n_attached += 1

    print(f"    Attachment: {n_kinematic} kinematic, {n_attached} soft, {n_free} free", flush=True)

    attachment_body_idx.from_numpy(attach_idx)
    attachment_offset.from_numpy(attach_offset)
    attachment_weight.from_numpy(attach_weight)
    inv_mass.from_numpy(inv_mass_arr)

    return n_kinematic + n_attached, boundary_verts


def init_particles_from_mesh(mesh, body_vertices, body_faces):
    global cloth_faces_np
    positions = mesh.vertices.copy()
    cloth_faces_np = mesh.faces.copy()
    positions = push_cloth_outside_body(positions, body_vertices, body_faces, margin=COLLISION_MARGIN + 0.005)
    n_part = len(positions)
    n_particles[None] = n_part
    print(f"    Particles: {n_part}, Faces: {len(cloth_faces_np)}", flush=True)

    pmin, pmax = positions.min(axis=0), positions.max(axis=0)
    extent = (pmax - pmin).max() * 3.0
    center = (pmin + pmax) / 2
    orig = center - extent / 2
    orig[1] = min(orig[1], -0.5)
    dx[None] = extent / GRID_RES
    inv_dx[None] = GRID_RES / extent
    origin[None] = ti.Vector(orig.tolist())
    print(f"    Grid: dx={dx[None]:.4f}, extent={extent:.2f}", flush=True)

    pos_padded = np.zeros((MAX_PARTICLES, 3), dtype=np.float32)
    pos_padded[:n_part] = positions
    x.from_numpy(pos_padded)
    v.from_numpy(np.zeros((MAX_PARTICLES, 3), dtype=np.float32))
    C.from_numpy(np.zeros((MAX_PARTICLES, 3, 3), dtype=np.float32))
    F_init = np.zeros((MAX_PARTICLES, 3, 3), dtype=np.float32)
    for i in range(n_part):
        F_init[i] = np.eye(3)
    F.from_numpy(F_init)

    area = mesh.area
    total_mass = area * DENSITY
    mass_per_particle = total_mass / n_part
    vol_per_particle = area * 0.001 / n_part
    mass_arr = np.zeros(MAX_PARTICLES, dtype=np.float32)
    vol_arr = np.zeros(MAX_PARTICLES, dtype=np.float32)
    mass_arr[:n_part] = mass_per_particle
    vol_arr[:n_part] = vol_per_particle
    p_mass.from_numpy(mass_arr)
    p_vol.from_numpy(vol_arr)
    print(f"    Area: {area:.4f} m^2, Mass: {total_mass:.4f} kg", flush=True)
    return positions


def save_cloth_mesh(path, faces):
    positions = x.to_numpy()[:n_particles[None]]
    with open(path, 'w') as f:
        for p in positions:
            f.write(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")
        for face in faces:
            f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")


def save_body_mesh(path, vertices, faces):
    with open(path, 'w') as f:
        for vert in vertices:
            f.write(f"v {vert[0]:.6f} {vert[1]:.6f} {vert[2]:.6f}\n")
        for face in faces:
            f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")


# ============== Main ==============
def main():
    global cloth_faces_np
    print("=" * 60, flush=True)
    print("MPM Cloth v35 - Maximum Edge Constraints", flush=True)
    print("=" * 60, flush=True)

    data_dir = r"F:\mpm\data"
    output_dir = r"F:\mpm\output\running_v35"
    os.makedirs(output_dir, exist_ok=True)

    print("\n[1] Generating SMPLX animation...", flush=True)
    runner = SMPLXRunning(data_dir, gender='neutral')
    n_frames = 100
    run_sequence = runner.generate_running_sequence(n_frames, cycles=3.0)

    print("\n[2] Loading cloth mesh (NO subdivision)...", flush=True)
    cloth_path = os.path.join(data_dir, "tshirt-sim.obj")
    cloth_mesh = trimesh.load(cloth_path, force='mesh')
    print(f"    Original mesh: {len(cloth_mesh.vertices)} vertices, {len(cloth_mesh.faces)} faces", flush=True)

    verts, faces = run_sequence[0]
    print(f"    Body: {len(verts)} vertices, {len(faces)} faces", flush=True)

    print("\n[3] Building GPU SDF...", flush=True)
    build_sdf_gpu(verts, faces)

    print("\n[4] Initializing cloth...", flush=True)
    positions = init_particles_from_mesh(cloth_mesh, verts, faces)

    print("\n[5] Setting up edges for constraints...", flush=True)
    setup_edges(cloth_faces_np, positions)

    print("\n[6] Setting up soft attachment...", flush=True)
    setup_soft_attachment(positions, cloth_faces_np, verts)

    print("\n[7] Setting up collision grid...", flush=True)
    update_body_collision(verts, faces)
    update_body_velocities(verts, None)
    prev_verts = verts.copy()

    print(f"\n{'='*60}", flush=True)
    print(f"Particles: {n_particles[None]}", flush=True)
    print(f"Edges: {n_edges[None]}", flush=True)
    print(f"Material: E={YOUNG_MODULUS}, shear={SHEAR_STIFFNESS}, normal={NORMAL_STIFFNESS}", flush=True)
    print(f"Edge constraints: max_stretch={MAX_STRETCH}, min_stretch={MIN_STRETCH}", flush=True)
    print(f"Jacobi iterations per substep: {EDGE_CONSTRAINT_ITERS}", flush=True)
    print(f"{'='*60}\n", flush=True)

    total_start = time.time()
    sdf_rebuild_interval = 10

    for frame in range(n_frames):
        t0 = time.time()
        verts, faces = run_sequence[frame]
        update_body_velocities(verts, prev_verts)
        update_body_collision(verts, faces, prev_verts)

        if frame % sdf_rebuild_interval == 0 and frame > 0:
            build_sdf_gpu(verts, faces)

        for s in range(SUBSTEPS):
            clear_collision_grid()
            mesh_to_grid_collision()
            p2g()
            grid_op()
            g2p()
            apply_sdf_collision()
            apply_kinematic_attachment()
            # Jacobi edge constraint iterations
            for _ in range(EDGE_CONSTRAINT_ITERS):
                clear_corrections()
                accumulate_edge_corrections()
                apply_accumulated_corrections()

        prev_verts = verts.copy()
        stats = get_stats()
        edge_stats = get_edge_stats()
        dt = time.time() - t0

        save_cloth_mesh(os.path.join(output_dir, f"cloth_{frame:04d}.obj"), cloth_faces_np)
        save_body_mesh(os.path.join(output_dir, f"body_{frame:04d}.obj"), verts, faces)

        if frame % 5 == 0:
            print(f"Frame {frame:3d}: v={stats[0]:.2f} m/s, y=[{stats[1]:.3f},{stats[2]:.3f}], "
                  f"edge=[{edge_stats[1]:.2f},{edge_stats[0]:.2f}]x, violated={int(edge_stats[3])}, "
                  f"time={dt:.1f}s", flush=True)

        if stats[0] > 100 or np.isnan(stats[0]):
            print(f"UNSTABLE at frame {frame}!", flush=True)
            break

    total_time = time.time() - total_start
    print(f"\n{'='*60}", flush=True)
    print(f"Total: {total_time:.1f}s ({total_time/60:.2f} min)", flush=True)
    print(f"Output: {output_dir}/", flush=True)
    print(f"{'='*60}", flush=True)


if __name__ == "__main__":
    main()