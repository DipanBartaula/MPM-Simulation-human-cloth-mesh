"""
Quality-preserving mesh decimation v2
Uses vertex clustering and mesh optimization.
"""

import numpy as np
import trimesh
import os
from collections import defaultdict


def analyze_mesh(mesh, name="Mesh"):
    """Print mesh quality statistics"""
    vertices = mesh.vertices
    faces = mesh.faces

    # Compute face areas
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    areas = np.linalg.norm(cross, axis=1) / 2

    # Compute aspect ratios
    aspects = []
    for face in faces:
        e = [np.linalg.norm(vertices[face[i]] - vertices[face[(i+1)%3]]) for i in range(3)]
        if min(e) > 1e-10:
            aspects.append(max(e) / min(e))
    aspects = np.array(aspects)

    print(f"\n{name}:")
    print(f"  Vertices: {len(vertices)}, Faces: {len(faces)}")
    print(f"  Face areas: min={areas.min():.2e}, median={np.median(areas):.2e}, max={areas.max():.2e}")
    print(f"  Small faces (<1e-6): {100*(areas < 1e-6).sum()/len(areas):.1f}%")
    print(f"  Aspect ratios: median={np.median(aspects):.1f}, max={aspects.max():.1f}")
    print(f"  Bad aspect (>10): {100*(aspects > 10).sum()/len(aspects):.1f}%")

    return areas, aspects


def vertex_cluster_decimate(vertices, faces, grid_size=0.01):
    """
    Decimate mesh using vertex clustering.
    Groups vertices into grid cells and merges them.
    """
    print(f"\nVertex clustering with grid size {grid_size}...")

    # Compute grid cell for each vertex
    vmin = vertices.min(axis=0)
    cell_coords = ((vertices - vmin) / grid_size).astype(int)

    # Create mapping from cell to representative vertex
    cell_to_vertex = {}
    old_to_new = {}

    for i, cell in enumerate(cell_coords):
        cell_key = tuple(cell)
        if cell_key not in cell_to_vertex:
            cell_to_vertex[cell_key] = len(cell_to_vertex)
            # Store first vertex position for this cell
        old_to_new[i] = cell_to_vertex[cell_key]

    n_new_verts = len(cell_to_vertex)
    print(f"  Reduced to {n_new_verts} vertices")

    # Compute new vertex positions (average of all vertices in cell)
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

    # Remap faces
    new_faces = []
    for face in faces:
        new_face = [old_to_new[v] for v in face]
        # Skip degenerate faces
        if len(set(new_face)) == 3:
            new_faces.append(new_face)

    new_faces = np.array(new_faces)
    print(f"  Reduced to {len(new_faces)} faces")

    # Create mesh
    mesh = trimesh.Trimesh(vertices=new_verts, faces=new_faces, process=True)
    mesh.remove_degenerate_faces()
    mesh.remove_duplicate_faces()

    return mesh


def sample_and_project(mesh, n_points=8000):
    """
    Sample points evenly on surface and project original mesh connectivity.
    This creates a more uniform mesh.
    """
    print(f"\nSampling {n_points} points on surface...")

    from scipy.spatial import cKDTree

    # Sample points uniformly
    points, face_indices = trimesh.sample.sample_surface_even(mesh, n_points)
    print(f"  Got {len(points)} sample points")

    # Get nearest original vertices
    tree = cKDTree(mesh.vertices)
    _, nearest_orig = tree.query(points, k=1)

    # Create mapping: original vertex -> new vertex (if sampled)
    orig_to_new = {}
    for new_idx, orig_idx in enumerate(nearest_orig):
        if orig_idx not in orig_to_new:
            orig_to_new[orig_idx] = new_idx

    # Only keep faces where all three vertices were sampled
    # (This is conservative and loses many faces)

    # Alternative: use Delaunay of sampled points (but wrong topology)

    # Best: use the sampled points and reconstruct connectivity
    # This is complex for non-convex meshes

    return points, face_indices


def uniform_sampling_decimate(mesh, target_verts=8000):
    """
    Create uniformly sampled mesh by:
    1. Even sampling on surface
    2. Using original face connectivity where possible
    3. Reconstructing missing connectivity
    """
    from scipy.spatial import cKDTree

    print(f"\nUniform sampling to ~{target_verts} vertices...")

    # Sample points uniformly on surface
    points, face_indices = trimesh.sample.sample_surface_even(mesh, target_verts)
    print(f"  Sampled {len(points)} points")

    # For each sampled point, find the closest original vertex
    tree = cKDTree(mesh.vertices)
    distances, closest_orig = tree.query(points, k=1)

    # Select unique original vertices (take closest sample for each)
    # This gives us a subset of original vertices that's well-distributed
    used_orig = set()
    selected_samples = []
    selected_orig = []

    for i, orig_idx in enumerate(closest_orig):
        if orig_idx not in used_orig:
            used_orig.add(orig_idx)
            selected_samples.append(i)
            selected_orig.append(orig_idx)

    print(f"  Selected {len(selected_orig)} unique original vertices")

    # Create mapping from old vertex indices to new
    old_to_new = {old: new for new, old in enumerate(selected_orig)}

    # Filter faces - only keep faces where all 3 vertices are in our selection
    new_faces = []
    for face in mesh.faces:
        if all(v in old_to_new for v in face):
            new_face = [old_to_new[v] for v in face]
            if len(set(new_face)) == 3:  # No degenerate
                new_faces.append(new_face)

    print(f"  Kept {len(new_faces)} faces from original connectivity")

    if len(new_faces) < 1000:
        print("  Too few faces preserved, trying vertex clustering instead...")
        return None

    # Use original vertex positions for selected vertices
    new_verts = mesh.vertices[selected_orig]

    # Create mesh
    new_mesh = trimesh.Trimesh(vertices=new_verts, faces=np.array(new_faces), process=True)
    new_mesh.remove_degenerate_faces()

    return new_mesh


def improve_mesh_quality(mesh, iterations=3):
    """
    Improve mesh quality through edge-based smoothing.
    """
    print(f"\nImproving mesh quality ({iterations} iterations)...")

    vertices = mesh.vertices.copy()
    faces = mesh.faces

    # Build edge adjacency
    adjacency = defaultdict(set)
    for face in faces:
        for i in range(3):
            adjacency[face[i]].add(face[(i+1) % 3])
            adjacency[face[(i+1) % 3]].add(face[i])

    # Find boundary vertices (don't move these)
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

    print(f"  Found {len(boundary_verts)} boundary vertices")

    # Laplacian smoothing
    for it in range(iterations):
        new_vertices = vertices.copy()

        for v_idx in range(len(vertices)):
            if v_idx in boundary_verts:
                continue
            if v_idx not in adjacency or len(adjacency[v_idx]) == 0:
                continue

            neighbors = list(adjacency[v_idx])
            centroid = vertices[neighbors].mean(axis=0)

            # Move towards centroid (gentle smoothing)
            alpha = 0.3
            new_vertices[v_idx] = (1 - alpha) * vertices[v_idx] + alpha * centroid

        vertices = new_vertices

    result = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    trimesh.repair.fix_normals(result)

    return result


def main():
    print("="*60)
    print("QUALITY-PRESERVING DECIMATION v2")
    print("="*60)

    input_path = "F:/mpm/data/tshirt-final.obj"

    print(f"\nLoading: {input_path}")
    mesh = trimesh.load(input_path, force='mesh')
    analyze_mesh(mesh, "Original (tshirt-final)")

    # Method 1: Vertex clustering
    print("\n" + "-"*40)
    print("METHOD 1: Vertex Clustering")
    print("-"*40)

    # Try different grid sizes
    for grid_size in [0.008, 0.010, 0.012]:
        clustered = vertex_cluster_decimate(mesh.vertices, mesh.faces, grid_size=grid_size)
        print(f"\nGrid size = {grid_size}:")
        analyze_mesh(clustered, f"  Clustered (grid={grid_size})")

    # Choose grid size that gives ~8000-10000 vertices
    best_grid = 0.010
    clustered = vertex_cluster_decimate(mesh.vertices, mesh.faces, grid_size=best_grid)

    # Improve quality
    improved = improve_mesh_quality(clustered, iterations=5)
    analyze_mesh(improved, "After smoothing")

    # Method 2: Uniform sampling
    print("\n" + "-"*40)
    print("METHOD 2: Uniform Sampling")
    print("-"*40)
    sampled = uniform_sampling_decimate(mesh, target_verts=8000)
    if sampled is not None:
        analyze_mesh(sampled, "Uniform sampled")
        improved_sampled = improve_mesh_quality(sampled, iterations=5)
        analyze_mesh(improved_sampled, "After smoothing")

    # Choose best result
    print("\n" + "-"*40)
    print("SELECTING BEST RESULT")
    print("-"*40)

    best_mesh = improved  # Start with clustered result

    # Compare with sampled if available
    if sampled is not None:
        _, aspects_clustered = analyze_mesh(improved, "Clustered+smoothed")
        _, aspects_sampled = analyze_mesh(improved_sampled, "Sampled+smoothed")

        # Choose mesh with better median aspect ratio
        if np.median(aspects_sampled) < np.median(aspects_clustered):
            best_mesh = improved_sampled
            print("\nSelected: Sampled+smoothed")
        else:
            best_mesh = improved
            print("\nSelected: Clustered+smoothed")

    # Save result
    output_path = "F:/mpm/data/tshirt-quality.obj"
    print(f"\nSaving to: {output_path}")
    best_mesh.export(output_path)

    # Final comparison
    print("\n" + "="*60)
    print("FINAL COMPARISON")
    print("="*60)

    old = trimesh.load("F:/mpm/data/tshirt-decimated.obj", force='mesh')
    analyze_mesh(old, "Old (tshirt-decimated)")
    analyze_mesh(best_mesh, "New (tshirt-quality)")


if __name__ == "__main__":
    main()
