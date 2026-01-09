"""Create final quality cloth mesh for simulation (~8000 vertices)"""

import numpy as np
import trimesh
from collections import defaultdict


def analyze_mesh(mesh, name="Mesh"):
    vertices = mesh.vertices
    faces = mesh.faces

    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    areas = np.linalg.norm(cross, axis=1) / 2

    aspects = []
    for face in faces:
        e = [np.linalg.norm(vertices[face[i]] - vertices[face[(i+1)%3]]) for i in range(3)]
        if min(e) > 1e-10:
            aspects.append(max(e) / min(e))
    aspects = np.array(aspects)

    print(f"\n{name}:")
    print(f"  Vertices: {len(vertices)}, Faces: {len(faces)}")
    print(f"  Small faces: {100*(areas < 1e-6).sum()/len(areas):.1f}%")
    print(f"  Median aspect: {np.median(aspects):.2f}")
    print(f"  Bad aspect (>10): {100*(aspects > 10).sum()/len(aspects):.1f}%")

    return areas, aspects


def vertex_cluster(vertices, faces, grid_size):
    vmin = vertices.min(axis=0)
    cell_coords = ((vertices - vmin) / grid_size).astype(int)

    cell_to_vertex = {}
    old_to_new = {}

    for i, cell in enumerate(cell_coords):
        cell_key = tuple(cell)
        if cell_key not in cell_to_vertex:
            cell_to_vertex[cell_key] = len(cell_to_vertex)
        old_to_new[i] = cell_to_vertex[cell_key]

    n_new_verts = len(cell_to_vertex)

    new_verts = np.zeros((n_new_verts, 3))
    vert_counts = np.zeros(n_new_verts)

    for i, cell in enumerate(cell_coords):
        cell_key = tuple(cell)
        new_idx = cell_to_vertex[cell_key]
        new_verts[new_idx] += vertices[i]
        vert_counts[new_idx] += 1

    for i in range(n_new_verts):
        if vert_counts[i] > 0:
            new_verts[i] /= vert_counts[i]

    new_faces = []
    for face in faces:
        new_face = [old_to_new[v] for v in face]
        if len(set(new_face)) == 3:
            new_faces.append(new_face)

    mesh = trimesh.Trimesh(vertices=new_verts, faces=np.array(new_faces), process=True)
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.update_faces(mesh.unique_faces())

    return mesh


def smooth_mesh(mesh, iterations=5):
    vertices = mesh.vertices.copy()
    faces = mesh.faces

    adjacency = defaultdict(set)
    for face in faces:
        for i in range(3):
            adjacency[face[i]].add(face[(i+1) % 3])
            adjacency[face[(i+1) % 3]].add(face[i])

    edge_count = defaultdict(int)
    for face in faces:
        for i in range(3):
            e = tuple(sorted([face[i], face[(i+1) % 3]]))
            edge_count[e] += 1

    boundary_verts = set()
    for e, count in edge_count.items():
        if count == 1:
            boundary_verts.add(e[0])
            boundary_verts.add(e[1])

    for _ in range(iterations):
        new_vertices = vertices.copy()
        for v_idx in range(len(vertices)):
            if v_idx in boundary_verts:
                continue
            if v_idx not in adjacency or len(adjacency[v_idx]) == 0:
                continue

            neighbors = list(adjacency[v_idx])
            centroid = vertices[neighbors].mean(axis=0)
            alpha = 0.3
            new_vertices[v_idx] = (1 - alpha) * vertices[v_idx] + alpha * centroid

        vertices = new_vertices

    result = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    trimesh.repair.fix_normals(result)
    return result


print("="*60)
print("CREATING FINAL SIMULATION MESH")
print("="*60)

# Load original high-quality mesh
mesh = trimesh.load("F:/mpm/data/tshirt-final.obj", force='mesh')
analyze_mesh(mesh, "Original")

# Try different grid sizes to get ~8000 vertices
print("\nSearching for optimal grid size...")
for grid_size in [0.014, 0.015, 0.016, 0.017, 0.018]:
    result = vertex_cluster(mesh.vertices, mesh.faces, grid_size)
    print(f"  Grid {grid_size}: {len(result.vertices)} verts, {len(result.faces)} faces")

# Use grid size that gives ~8000 vertices
grid_size = 0.016
print(f"\nUsing grid size = {grid_size}")
result = vertex_cluster(mesh.vertices, mesh.faces, grid_size)
result = smooth_mesh(result, iterations=5)

analyze_mesh(result, "Final mesh")

# Save
output_path = "F:/mpm/data/tshirt-sim.obj"
print(f"\nSaving to: {output_path}")
result.export(output_path)

# Compare with old
old = trimesh.load("F:/mpm/data/tshirt-decimated.obj", force='mesh')
print("\n" + "="*60)
print("COMPARISON: Old vs New")
print("="*60)
analyze_mesh(old, "Old (tshirt-decimated)")
analyze_mesh(result, "New (tshirt-sim)")
