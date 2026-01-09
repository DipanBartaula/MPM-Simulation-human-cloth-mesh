import trimesh
import numpy as np
import torch
import smplx

# Load t-shirt mesh
cloth = trimesh.load('F:/mpm/data/tshirt-final.obj')
print('T-shirt bounds:')
print(f'  Min: {cloth.bounds[0]}')
print(f'  Max: {cloth.bounds[1]}')
cloth_center_y = (cloth.bounds[0][1] + cloth.bounds[1][1])/2
print(f'  Center Y: {cloth_center_y:.3f}')

# Check SMPLX body position (with translation we added)
model = smplx.create('F:/mpm/data', model_type='smplx', gender='neutral', ext='npz')
transl = torch.tensor([[0.0, 0.95, 0.0]])  # Our translation
output = model(transl=transl, return_verts=True)
verts = output.vertices.detach().numpy()[0]
print(f'\nSMPLX body (with y+0.95 translation):')
print(f'  Min: {verts.min(axis=0)}')
print(f'  Max: {verts.max(axis=0)}')
body_center_y = (verts.min(axis=0)[1] + verts.max(axis=0)[1])/2
print(f'  Center Y: {body_center_y:.3f}')

# Torso region (upper body, not head)
torso_mask = (verts[:, 1] > body_center_y - 0.2) & (verts[:, 1] < body_center_y + 0.3)
torso_verts = verts[torso_mask]
print(f'\nTorso region:')
print(f'  Min: {torso_verts.min(axis=0)}')
print(f'  Max: {torso_verts.max(axis=0)}')
torso_y = (torso_verts.min(axis=0)[1] + torso_verts.max(axis=0)[1])/2
print(f'  Torso center Y: {torso_y:.3f}')

print(f'\n=== OFFSET NEEDED ===')
print(f'Cloth center Y: {cloth_center_y:.3f}')
print(f'Body torso Y:   {torso_y:.3f}')
print(f'Cloth needs to move DOWN by: {cloth_center_y - torso_y:.3f}')
