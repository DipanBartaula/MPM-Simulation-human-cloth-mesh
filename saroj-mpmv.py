"""
MPM Cloth Simulation v28 - SDF Collision + High Quality
Key improvements over v27:
1. SDF-based collision with position push-out (fixes penetration)
2. Auto-initialize cloth OUTSIDE body (generalizable)
3. Higher particle count via mesh subdivision
4. Proper collision margin maintained at all times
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

ti.init(arch=ti.cuda, default_fp=ti.f32, random_seed=42)  # Seed for determinism

# ============== Parameters ==============
GRID_RES = 256  # Higher resolution for better collision
MAX_PARTICLES = 50000  # Support more particles
DT = 0.04 / 500  # Smaller dt for stability with more particles
SUBSTEPS = 500

# Material parameters - soft cloth
YOUNG_MODULUS = 20.0   # Softer for natural draping
POISSON_RATIO = 0.3
SHEAR_STIFFNESS = 50.0  # Lower shear for flexibility
NORMAL_STIFFNESS = 50.0
DENSITY = 0.5  # Lighter cloth

GRAVITY = ti.Vector([0.0, -9.8, 0.0])
FRICTION = 0.4

# Collision parameters
COLLISION_MARGIN = 0.015  # 1.5cm minimum distance from body
SDF_GRID_RES = 128  # Resolution for SDF grid

# ============== Particle Data ==============
x = ti.Vector.field(3, dtype=ti.f32, shape=MAX_PARTICLES)
v = ti.Vector.field(3, dtype=ti.f32, shape=MAX_PARTICLES)
C = ti.Matrix.field(3, 3, dtype=ti.f32, shape=MAX_PARTICLES)
F = ti.Matrix.field(3, 3, dtype=ti.f32, shape=MAX_PARTICLES)
p_mass = ti.field(dtype=ti.f32, shape=MAX_PARTICLES)
p_vol = ti.field(dtype=ti.f32, shape=MAX_PARTICLES)
n_particles = ti.field(dtype=ti.i32, shape=())

# Grid
grid_v = ti.Vector.field(3, dtype=ti.f32, shape=(GRID_RES, GRID_RES, GRID_RES))
grid_m = ti.field(dtype=ti.f32, shape=(GRID_RES, GRID_RES, GRID_RES))

# SDF grid for body collision
sdf_grid = ti.field(dtype=ti.f32, shape=(SDF_GRID_RES, SDF_GRID_RES, SDF_GRID_RES))
sdf_grad = ti.Vector.field(3, dtype=ti.f32, shape=(SDF_GRID_RES, SDF_GRID_RES, SDF_GRID_RES))
sdf_origin = ti.Vector.field(3, dtype=ti.f32, shape=())
sdf_dx = ti.field(dtype=ti.f32, shape=())
sdf_inv_dx = ti.field(dtype=ti.f32, shape=())

# Mesh-based collision (velocity transfer)
grid_collider_v = ti.Vector.field(3, dtype=ti.f32, shape=(GRID_RES, GRID_RES, GRID_RES))
grid_collider_n = ti.Vector.field(3, dtype=ti.f32, shape=(GRID_RES, GRID_RES, GRID_RES))
grid_collider_w = ti.field(dtype=ti.f32, shape=(GRID_RES, GRID_RES, GRID_RES))

# Body mesh faces
MAX_BODY_FACES = 25000
body_face_centers = ti.Vector.field(3, dtype=ti.f32, shape=MAX_BODY_FACES)
body_face_normals = ti.Vector.field(3, dtype=ti.f32, shape=MAX_BODY_FACES)
body_face_velocities = ti.Vector.field(3, dtype=ti.f32, shape=MAX_BODY_FACES)
n_body_faces = ti.field(dtype=ti.i32, shape=())

# Attachment data
attachment_body_idx = ti.field(dtype=ti.i32, shape=MAX_PARTICLES)
attachment_offset = ti.Vector.field(3, dtype=ti.f32, shape=MAX_PARTICLES)
attachment_weight = ti.field(dtype=ti.f32, shape=MAX_PARTICLES)

# Body vertices
MAX_BODY_VERTS = 10500
body_verts = ti.Vector.field(3, dtype=ti.f32, shape=MAX_BODY_VERTS)
body_vertex_velocities = ti.Vector.field(3, dtype=ti.f32, shape=MAX_BODY_VERTS)

# Grid params
dx = ti.field(dtype=ti.f32, shape=())
inv_dx = ti.field(dtype=ti.f32, shape=())
origin = ti.Vector.field(3, dtype=ti.f32, shape=())

cloth_faces_np = None


@ti.func
def qr_decomposition_3x3(A: ti.types.matrix(3, 3, ti.f32)):
    """QR decomposition using Gram-Schmidt"""
    a1 = ti.Vector([A[0, 0], A[1, 0], A[2, 0]])
    a2 = ti.Vector([A[0, 1], A[1, 1], A[2, 1]])
    a3 = ti.Vector([A[0, 2], A[1, 2], A[2, 2]])

    u1 = a1
    e1 = u1 / ti.max(u1.norm(), 1e-10)

    u2 = a2 - a2.dot(e1) * e1
    e2 = u2 / ti.max(u2.norm(), 1e-10)

    u3 = a3 - a3.dot(e1) * e1 - a3.dot(e2) * e2
    e3 = u3 / ti.max(u3.norm(), 1e-10)

    Q = ti.Matrix([
        [e1[0], e2[0], e3[0]],
        [e1[1], e2[1], e3[1]],
        [e1[2], e2[2], e3[2]]
    ])
    R = Q.transpose() @ A
    return Q, R


@ti.func
def compute_anisotropic_stress(F_local: ti.types.matrix(3, 3, ti.f32)):
    """Anisotropic stress from MPMAvatar paper"""
    Q, R = qr_decomposition_3x3(F_local)

    R11, R12, R22 = R[0, 0], R[0, 1], R[1, 1]
    R13, R23, R33 = R[0, 2], R[1, 2], R[2, 2]

    dPsi_dR = ti.Matrix.zero(ti.f32, 3, 3)

    # Normal term
    if R33 <= 1.0:
        dPsi_dR[2, 2] = -NORMAL_STIFFNESS * (1.0 - R33) ** 2

    # Shear term
    dPsi_dR[0, 2] = SHEAR_STIFFNESS * R13
    dPsi_dR[1, 2] = SHEAR_STIFFNESS * R23

    # In-plane (fixed corotated)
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
    """Trilinear interpolation of SDF value"""
    # Convert to SDF grid coordinates
    grid_pos = (pos - sdf_origin[None]) * sdf_inv_dx[None]
    base = ti.cast(grid_pos, ti.i32)
    frac = grid_pos - ti.cast(base, ti.f32)

    # Clamp to valid range
    base = ti.max(ti.min(base, SDF_GRID_RES - 2), 0)

    # Trilinear interpolation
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
    """Trilinear interpolation of SDF gradient"""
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
    """Particle to Grid transfer"""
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
    """Grid operations with velocity-based collision"""
    for i, j, k in grid_m:
        if grid_m[i, j, k] > 1e-10:
            grid_v[i, j, k] /= grid_m[i, j, k]
            grid_v[i, j, k] += DT * GRAVITY
            grid_v[i, j, k] *= 0.999

            # Grid boundaries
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

            # Velocity-based collision from mesh transfer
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
    """Grid to Particle transfer"""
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

        # Update deformation gradient
        F[p] = (ti.Matrix.identity(ti.f32, 3) + DT * new_C) @ F[p]

        # Clamp singular values
        U, sig, V = ti.svd(F[p])
        sig_clamped = ti.Vector([
            ti.max(0.1, ti.min(sig[0, 0], 4.0)),
            ti.max(0.1, ti.min(sig[1, 1], 4.0)),
            ti.max(0.1, ti.min(sig[2, 2], 4.0))
        ])
        F[p] = U @ ti.Matrix([
            [sig_clamped[0], 0, 0],
            [0, sig_clamped[1], 0],
            [0, 0, sig_clamped[2]]
        ]) @ V.transpose()


@ti.kernel
def apply_sdf_collision():
    """
    Position-based collision using SDF.
    Push particles OUT if inside body + margin.
    This is the KEY fix for penetration!
    """
    for p in range(n_particles[None]):
        # Skip kinematically attached particles
        if attachment_weight[p] > 0.8:
            continue

        # Query SDF at particle position
        sdf_val = trilinear_interp_sdf(x[p])

        # If inside body + margin
        if sdf_val < COLLISION_MARGIN:
            # Get gradient (outward normal)
            grad = trilinear_interp_grad(x[p])
            grad_norm = grad.norm()

            if grad_norm > 1e-6:
                normal = grad / grad_norm

                # Push OUT to surface + margin
                push_dist = COLLISION_MARGIN - sdf_val
                x[p] += normal * push_dist

                # Kill inward velocity component
                v_n = v[p].dot(normal)
                if v_n < 0:
                    # Apply friction
                    v_t = v[p] - v_n * normal
                    v_t_norm = v_t.norm()
                    if v_t_norm > 1e-6:
                        friction_mag = ti.min(FRICTION * ti.abs(v_n), v_t_norm)
                        v_t = v_t * (1.0 - friction_mag / v_t_norm)
                    v[p] = v_t


@ti.kernel
def apply_kinematic_attachment():
    """Enforce kinematic constraints on attached vertices"""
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
def apply_distance_failsafe():
    """Failsafe to prevent catastrophic falling"""
    for p in range(n_particles[None]):
        if attachment_body_idx[p] >= 0:
            body_y = body_verts[attachment_body_idx[p]][1]
            if x[p][1] < body_y - 0.30:
                x[p][1] = body_y - 0.30
                if v[p][1] < 0:
                    v[p][1] = 0.0


@ti.kernel
def clear_collision_grid():
    """Clear collision transfer grid"""
    for i, j, k in grid_collider_w:
        grid_collider_v[i, j, k] = ti.Vector.zero(ti.f32, 3)
        grid_collider_n[i, j, k] = ti.Vector.zero(ti.f32, 3)
        grid_collider_w[i, j, k] = 0.0


@ti.kernel
def mesh_to_grid_collision():
    """Transfer body mesh to grid (Algorithm 1 from MPMAvatar)"""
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


def build_sdf_from_mesh(vertices, faces):
    """
    Build SDF grid from body mesh using KDTree.
    Positive = outside, Negative = inside.
    """
    print("  Building SDF grid...")
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces)

    # Compute bounding box with margin
    bbox_min = vertices.min(axis=0) - 0.3
    bbox_max = vertices.max(axis=0) + 0.3
    extent = bbox_max - bbox_min

    # Store SDF parameters
    sdf_origin[None] = ti.Vector(bbox_min.tolist())
    sdf_dx[None] = extent.max() / SDF_GRID_RES
    sdf_inv_dx[None] = SDF_GRID_RES / extent.max()

    # Generate grid points
    lin = np.linspace(0, SDF_GRID_RES - 1, SDF_GRID_RES)
    grid_pts = np.stack(np.meshgrid(lin, lin, lin, indexing='ij'), axis=-1)
    grid_pts = grid_pts.reshape(-1, 3)
    grid_pts = grid_pts * sdf_dx[None] + bbox_min

    # Compute signed distances using trimesh
    # Use proximity query for better accuracy
    closest_pts, distances, face_ids = mesh.nearest.on_surface(grid_pts)

    # Determine sign using face normals
    face_normals = mesh.face_normals[face_ids]
    to_point = grid_pts - closest_pts
    dots = np.sum(to_point * face_normals, axis=1)
    signs = np.sign(dots)
    signs[signs == 0] = 1  # On surface = outside

    signed_distances = distances * signs

    # Reshape to grid
    sdf_values = signed_distances.reshape(SDF_GRID_RES, SDF_GRID_RES, SDF_GRID_RES)
    sdf_grid.from_numpy(sdf_values.astype(np.float32))

    # Compute gradients (central differences)
    grad_x = np.zeros_like(sdf_values)
    grad_y = np.zeros_like(sdf_values)
    grad_z = np.zeros_like(sdf_values)

    grad_x[1:-1, :, :] = (sdf_values[2:, :, :] - sdf_values[:-2, :, :]) / (2 * sdf_dx[None])
    grad_y[:, 1:-1, :] = (sdf_values[:, 2:, :] - sdf_values[:, :-2, :]) / (2 * sdf_dx[None])
    grad_z[:, :, 1:-1] = (sdf_values[:, :, 2:] - sdf_values[:, :, :-2]) / (2 * sdf_dx[None])

    # Handle boundaries
    grad_x[0, :, :] = grad_x[1, :, :]
    grad_x[-1, :, :] = grad_x[-2, :, :]
    grad_y[:, 0, :] = grad_y[:, 1, :]
    grad_y[:, -1, :] = grad_y[:, -2, :]
    grad_z[:, :, 0] = grad_z[:, :, 1]
    grad_z[:, :, -1] = grad_z[:, :, -2]

    gradients = np.stack([grad_x, grad_y, grad_z], axis=-1)
    sdf_grad.from_numpy(gradients.astype(np.float32))

    print(f"  SDF range: [{sdf_values.min():.3f}, {sdf_values.max():.3f}]")
    return sdf_values


def subdivide_mesh(mesh, iterations=1):
    """Subdivide mesh to increase particle count"""
    for _ in range(iterations):
        mesh = mesh.subdivide()
    return mesh


def push_cloth_outside_body(cloth_positions, body_vertices, body_faces, margin=0.02):
    """
    Auto-initialize cloth OUTSIDE body.
    For each cloth vertex inside body, push it out.
    """
    print("  Ensuring cloth is outside body...")

    body_mesh = trimesh.Trimesh(vertices=body_vertices, faces=body_faces)

    # Query signed distance for all cloth points
    closest_pts, distances, face_ids = body_mesh.nearest.on_surface(cloth_positions)

    # Determine sign
    face_normals = body_mesh.face_normals[face_ids]
    to_point = cloth_positions - closest_pts
    dots = np.sum(to_point * face_normals, axis=1)
    signs = np.sign(dots)
    signs[signs == 0] = 1

    signed_dists = distances * signs

    # Find points inside or too close
    inside_mask = signed_dists < margin
    n_inside = inside_mask.sum()

    if n_inside > 0:
        print(f"  Found {n_inside} vertices inside/near body, pushing out...")

        # Push them out along normal
        normals = face_normals[inside_mask]
        push_dists = margin - signed_dists[inside_mask]

        cloth_positions[inside_mask] += normals * push_dists[:, np.newaxis]

    return cloth_positions


def find_boundary_vertices(faces, n_vertices):
    """Find boundary vertices of a mesh"""
    edge_count = defaultdict(int)
    for face in faces:
        edges = [
            tuple(sorted([face[0], face[1]])),
            tuple(sorted([face[1], face[2]])),
            tuple(sorted([face[2], face[0]]))
        ]
        for edge in edges:
            edge_count[edge] += 1

    boundary_edges = [e for e, count in edge_count.items() if count == 1]
    boundary_verts = set()
    for e in boundary_edges:
        boundary_verts.add(e[0])
        boundary_verts.add(e[1])

    return boundary_verts, boundary_edges


def compute_face_data(vertices, faces, prev_vertices=None, frame_dt=1.0/30.0):
    """Compute face centers, normals, and velocities"""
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
    """Update body mesh collision data"""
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
    """Compute per-vertex body velocities"""
    n_verts = len(vertices)
    vel_padded = np.zeros((MAX_BODY_VERTS, 3), dtype=np.float32)

    if prev_vertices is not None:
        velocities = (vertices - prev_vertices) / frame_dt
        vel_padded[:n_verts] = velocities

    body_vertex_velocities.from_numpy(vel_padded)


def setup_smart_attachment(cloth_positions, cloth_faces, body_vertices):
    """
    Auto-detect attachment regions.
    Reduced attachment weights for more natural draping.
    """
    boundary_verts, _ = find_boundary_vertices(cloth_faces, len(cloth_positions))
    print(f"  Found {len(boundary_verts)} boundary vertices")

    body_tree = cKDTree(body_vertices)
    n_part = len(cloth_positions)

    boundary_positions = cloth_positions[list(boundary_verts)]
    boundary_tree = cKDTree(boundary_positions)
    dist_to_boundary, _ = boundary_tree.query(cloth_positions)
    max_boundary_dist = dist_to_boundary.max()

    attach_idx = np.full(MAX_PARTICLES, -1, dtype=np.int32)
    attach_offset = np.zeros((MAX_PARTICLES, 3), dtype=np.float32)
    attach_weight = np.zeros(MAX_PARTICLES, dtype=np.float32)

    BOUNDARY_RADIUS = 0.06  # Smaller radius
    GRADIENT_ZONE = 0.08

    n_kinematic = 0
    n_strong = 0
    n_light = 0

    for p in range(n_part):
        dist_body, idx_body = body_tree.query(cloth_positions[p])
        attach_idx[p] = idx_body
        attach_offset[p] = cloth_positions[p] - body_vertices[idx_body]

        if p in boundary_verts and dist_body < BOUNDARY_RADIUS:
            attach_weight[p] = 1.0
            n_kinematic += 1
        elif dist_to_boundary[p] < GRADIENT_ZONE:
            t = dist_to_boundary[p] / GRADIENT_ZONE
            attach_weight[p] = 0.3 - 0.2 * t  # Lower weights: 0.3 -> 0.1
            n_strong += 1
        else:
            t = min(dist_to_boundary[p] / max_boundary_dist, 1.0)
            attach_weight[p] = 0.08 * (1.0 - t * 0.5)  # Much lighter: 0.08 -> 0.04
            n_light += 1

    print(f"  Attachment: {n_kinematic} kinematic, {n_strong} gradient, {n_light} light")

    attachment_body_idx.from_numpy(attach_idx)
    attachment_offset.from_numpy(attach_offset)
    attachment_weight.from_numpy(attach_weight)

    return n_kinematic + n_strong + n_light, boundary_verts


def init_particles_from_mesh(mesh, body_vertices, body_faces):
    """Initialize particles from mesh, ensuring they're outside body"""
    global cloth_faces_np

    positions = mesh.vertices.copy()
    cloth_faces_np = mesh.faces.copy()

    # AUTO-PUSH cloth outside body (no hardcoded y_offset!)
    positions = push_cloth_outside_body(positions, body_vertices, body_faces, margin=COLLISION_MARGIN + 0.005)

    n_part = len(positions)
    n_particles[None] = n_part
    print(f"  Particles: {n_part}, Faces: {len(cloth_faces_np)}")

    # Setup grid
    pmin, pmax = positions.min(axis=0), positions.max(axis=0)
    extent = (pmax - pmin).max() * 3.0
    center = (pmin + pmax) / 2
    orig = center - extent / 2
    orig[1] = min(orig[1], -0.5)

    dx[None] = extent / GRID_RES
    inv_dx[None] = GRID_RES / extent
    origin[None] = ti.Vector(orig.tolist())
    print(f"  Grid: dx={dx[None]:.4f}, extent={extent:.2f}")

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

    print(f"  Area: {area:.4f} m^2, Mass: {total_mass:.4f} kg")

    return positions


def save_cloth_mesh(path, faces):
    """Save cloth mesh to OBJ"""
    positions = x.to_numpy()[:n_particles[None]]
    with open(path, 'w') as f:
        for p in positions:
            f.write(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")
        for face in faces:
            f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")


def save_body_mesh(path, vertices, faces):
    """Save body mesh to OBJ"""
    with open(path, 'w') as f:
        for vert in vertices:
            f.write(f"v {vert[0]:.6f} {vert[1]:.6f} {vert[2]:.6f}\n")
        for face in faces:
            f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")


def main():
    global cloth_faces_np
    print("=" * 60)
    print("MPM Cloth v28 - SDF Collision + High Quality")
    print("SDF push-out + Auto-init outside body + More particles")
    print("=" * 60)

    data_dir = r"F:\mpm\data"
    output_dir = r"F:\mpm\output\running_v28"
    os.makedirs(output_dir, exist_ok=True)

    print("\n[1] Generating SMPLX running animation...")
    runner = SMPLXRunning(data_dir, gender='neutral')
    n_frames = 100
    run_sequence = runner.generate_running_sequence(n_frames, cycles=3.0)

    print("\n[2] Loading and subdividing cloth mesh...")
    cloth_path = os.path.join(data_dir, "tshirt-sim.obj")
    if not os.path.exists(cloth_path):
        cloth_path = os.path.join(data_dir, "tshirt-decimated.obj")

    cloth_mesh = trimesh.load(cloth_path, force='mesh')
    print(f"  Original: {len(cloth_mesh.vertices)} vertices")

    # Subdivide for more particles
    cloth_mesh = subdivide_mesh(cloth_mesh, iterations=2)
    print(f"  After subdivision: {len(cloth_mesh.vertices)} vertices")

    verts, faces = run_sequence[0]
    print(f"  Body: {len(verts)} vertices, {len(faces)} faces")

    print("\n[3] Building body SDF...")
    build_sdf_from_mesh(verts, faces)

    print("\n[4] Initializing cloth (auto-pushed outside body)...")
    positions = init_particles_from_mesh(cloth_mesh, verts, faces)

    print("\n[5] Setting up attachment...")
    n_attached, boundary_verts = setup_smart_attachment(positions, cloth_faces_np, verts)

    print("\n[6] Setting up collision...")
    update_body_collision(verts, faces)
    update_body_velocities(verts, None)
    prev_verts = verts.copy()

    print(f"\n{'='*60}")
    print(f"Parameters: dt={DT:.6f}, substeps={SUBSTEPS}")
    print(f"Material: E={YOUNG_MODULUS}, nu={POISSON_RATIO}")
    print(f"Shear={SHEAR_STIFFNESS}, Normal={NORMAL_STIFFNESS}")
    print(f"Collision margin: {COLLISION_MARGIN*100:.1f}cm")
    print(f"Particles: {n_particles[None]}")
    print(f"{'='*60}")

    total_start = time.time()

    for frame in range(n_frames):
        t0 = time.time()

        verts, faces = run_sequence[frame]
        update_body_velocities(verts, prev_verts)
        update_body_collision(verts, faces, prev_verts)

        # Rebuild SDF every 10 frames for accuracy
        if frame % 10 == 0:
            build_sdf_from_mesh(verts, faces)

        for s in range(SUBSTEPS):
            clear_collision_grid()
            mesh_to_grid_collision()
            p2g()
            grid_op()
            g2p()
            apply_sdf_collision()  # NEW: Position-based collision with push-out
            apply_kinematic_attachment()
            apply_distance_failsafe()

        prev_verts = verts.copy()

        stats = get_stats()
        dt = time.time() - t0

        if frame % 2 == 0:
            save_cloth_mesh(os.path.join(output_dir, f"cloth_{frame:04d}.obj"), cloth_faces_np)
            save_body_mesh(os.path.join(output_dir, f"body_{frame:04d}.obj"), verts, faces)

        if frame % 10 == 0:
            print(f"Frame {frame:3d}: v={stats[0]:.2f} m/s, y=[{stats[1]:.3f},{stats[2]:.3f}], "
                  f"F_max={stats[4]:.2f}, time={dt:.2f}s")

        if stats[0] > 100 or np.isnan(stats[0]):
            print(f"UNSTABLE at frame {frame}!")
            break

    total_time = time.time() - total_start
    print(f"\nTotal: {total_time:.1f}s ({total_time/60:.2f} min)")
    print(f"Avg: {total_time/n_frames:.2f}s per frame")
    print(f"\nOutput: {output_dir}/")


if __name__ == "__main__":
    main()