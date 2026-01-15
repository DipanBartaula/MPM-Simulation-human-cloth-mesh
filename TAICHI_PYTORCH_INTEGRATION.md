# Taichi-PyTorch Integration Analysis

## Current MPM Implementation Status

### ✅ **YES - It's Implemented in Taichi**

The current MPM simulation (`mpm_cloth_v27.py`) is **fully implemented in Taichi**:

```python
import taichi as ti

# Initialize Taichi with CUDA backend
ti.init(arch=ti.cuda, default_fp=ti.f32)

# All simulation kernels use @ti.kernel decorator
@ti.kernel
def p2g():
    # Particle-to-Grid transfer
    ...

@ti.kernel
def grid_op():
    # Grid operations
    ...

@ti.kernel
def g2p():
    # Grid-to-Particle transfer
    ...
```

**Key Taichi Features Used:**
- `@ti.kernel` - Compiled GPU kernels (8 kernels total)
- `@ti.func` - Device functions (2 functions)
- `ti.Vector.field()` - Particle position/velocity storage
- `ti.Matrix.field()` - Deformation gradient F, APIC matrix C
- `ti.field()` - Scalar fields (mass, volume)

---

## ✅ **YES - It Runs on GPU (CUDA)**

**Line 28 of `mpm_cloth_v27.py`:**
```python
ti.init(arch=ti.cuda, default_fp=ti.f32)
```

**This means:**
- ✅ All `@ti.kernel` functions run on GPU
- ✅ 200³ grid (8 million cells) computed in parallel
- ✅ 7,534 particles updated in parallel
- ✅ Massive speedup vs CPU (~100x faster)

**Performance:**
- Measured: ~3.5 seconds per frame (400 substeps)
- On RTX 4060 (8GB VRAM)
- 100 frames in ~5.9 minutes

**Fallback Options:**
```python
ti.init(arch=ti.cpu)      # CPU fallback
ti.init(arch=ti.vulkan)   # Vulkan (cross-platform GPU)
ti.init(arch=ti.metal)    # macOS GPU
```

---

## ❌ **NO - Currently NOT Integrated with PyTorch**

**Current status:**
```python
# mpm_cloth_v27.py uses:
import taichi as ti      # ✅ YES
import numpy as np       # ✅ YES
import torch             # ❌ NO

# Data flow:
Taichi MPM → NumPy arrays → Save to disk
                               ↓
                         No PyTorch integration
```

**Evidence:**
- No `import torch` in `mpm_cloth_v27.py`
- No gradient tracking on MPM parameters
- No autograd connections
- Data exported to `.obj` files (mesh geometry only)

---

## 🔗 **CAN It Be Integrated with PyTorch?**

### **YES - Multiple Integration Methods Available**

### **Method 1: Taichi-PyTorch Bridge (Official)**

Taichi provides **official PyTorch interop** via `taichi.torch`:

```python
import taichi as ti
import torch

ti.init(arch=ti.cuda)

# Method A: Direct field conversion
x_taichi = ti.Vector.field(3, dtype=ti.f32, shape=1000)
x_torch = x_taichi.to_torch()  # Zero-copy conversion
x_torch.requires_grad = True    # Enable gradients

# Method B: External array
x_torch = torch.randn(1000, 3, device='cuda', requires_grad=True)
x_taichi = ti.Vector.field(3, dtype=ti.f32, shape=1000)
x_taichi.from_torch(x_torch)  # Zero-copy

# Forward pass
run_mpm_simulation()  # Updates x_taichi

# Backward pass
loss = compute_loss(x_taichi.to_torch())
loss.backward()  # Gradients flow back to x_torch
```

**Advantages:**
- ✅ Zero-copy memory transfer (same GPU memory)
- ✅ Minimal overhead
- ✅ Official support

**Limitations:**
- ⚠️ Taichi kernels are **not differentiable by default**
- ⚠️ Requires manual gradient computation

---

### **Method 2: Differentiable Taichi (Manual Gradients)**

Taichi supports **automatic differentiation** for kernels:

```python
import taichi as ti

ti.init(arch=ti.cuda)

# Enable autodiff
loss = ti.field(dtype=ti.f32, shape=(), needs_grad=True)
x = ti.field(dtype=ti.f32, shape=100, needs_grad=True)

@ti.kernel
def compute_loss():
    for i in x:
        loss[None] += x[i]**2

# Forward
with ti.ad.Tape(loss):
    compute_loss()

# Backward (automatic)
# Gradients stored in x.grad
```

**Then bridge to PyTorch:**
```python
# Get gradients from Taichi
grad_taichi = x.grad.to_numpy()
grad_torch = torch.from_numpy(grad_taichi)

# Use in PyTorch optimizer
optimizer.step(grad_torch)
```

**Advantages:**
- ✅ Taichi computes gradients automatically
- ✅ Efficient for simple operations

**Limitations:**
- ⚠️ Complex kernels may not support autodiff
- ⚠️ Requires rewriting kernels with `needs_grad=True`
- ⚠️ Not all Taichi operations are differentiable

---

### **Method 3: Finite Difference Approximation**

Use **numerical gradients** when analytical gradients are unavailable:

```python
def compute_gradient_finite_diff(param, epsilon=1e-4):
    """
    Approximate ∂Loss/∂param using finite differences
    """
    # Forward pass with param
    video_plus = run_mpm_and_render(param + epsilon)
    loss_plus = diffusion_loss(video_plus)

    # Forward pass with param - epsilon
    video_minus = run_mpm_and_render(param - epsilon)
    loss_minus = diffusion_loss(video_minus)

    # Central difference
    grad = (loss_plus - loss_minus) / (2 * epsilon)
    return grad

# Use in training
for param in mpm_parameters:
    grad = compute_gradient_finite_diff(param)
    param -= learning_rate * grad
```

**Advantages:**
- ✅ Works with **any** non-differentiable code
- ✅ No code changes to Taichi kernels needed
- ✅ Guaranteed to work

**Limitations:**
- ❌ Slow: requires 2N forward passes (N = number of parameters)
- ❌ Numerically unstable for small epsilon
- ❌ Memory intensive (2N simulations)

---

### **Method 4: PyTorch Re-implementation (Full Differentiability)**

Rewrite MPM entirely in **pure PyTorch**:

```python
import torch

def p2g_pytorch(x, v, F, grid_v, grid_m):
    """Particle-to-grid in pure PyTorch"""
    # All operations use torch.* functions
    # Fully differentiable
    for p in range(n_particles):
        base = torch.floor(x[p] * inv_dx - 0.5).long()
        fx = x[p] * inv_dx - base.float()

        # B-spline weights
        w = [0.5 * (1.5 - fx)**2,
             0.75 - (fx - 1.0)**2,
             0.5 * (fx - 0.5)**2]

        # Stress computation (differentiable)
        stress = compute_stress_pytorch(F[p])

        # Transfer to grid
        for i, j, k in itertools.product(range(3), repeat=3):
            offset = torch.tensor([i, j, k])
            idx = base + offset
            weight = w[i][0] * w[j][1] * w[k][2]

            grid_v[idx] += weight * mass * v[p]
            grid_m[idx] += weight * mass

    return grid_v, grid_m
```

**Advantages:**
- ✅ **Fully differentiable** - autograd tracks everything
- ✅ Gradients flow naturally through entire pipeline
- ✅ No manual gradient computation needed

**Limitations:**
- ❌ **Much slower** than Taichi (10-100x)
- ❌ Requires complete rewrite (~1000 lines)
- ❌ Less optimized than Taichi's compiler
- ❌ Memory intensive (stores entire computation graph)

---

## 🎯 **Recommended Approach for Phase 3**

### **Hybrid: Taichi Forward + Finite Difference Backward**

For your use case (learning MPM parameters from video diffusion):

```python
import taichi as ti
import torch
from phase3.model import create_video_diffusion_model
from phase3.utils import DiffusionScheduler

# Current Taichi simulation (unchanged)
ti.init(arch=ti.cuda)
# ... existing mpm_cloth_v27.py code ...

class TaichiMPMSimulator:
    """Wrapper for Taichi MPM with PyTorch gradient support"""

    def __init__(self):
        # Initialize Taichi simulation
        self.init_taichi_simulation()

    def simulate_and_render(
        self,
        young_modulus: float,
        poisson_ratio: float,
        shear_stiffness: float,
        # ... other parameters
    ) -> torch.Tensor:
        """
        Run Taichi simulation and return PyTorch tensor
        """
        # 1. Set parameters in Taichi
        set_material_params(young_modulus, poisson_ratio, shear_stiffness)

        # 2. Run Taichi MPM simulation
        for frame in range(num_frames):
            for substep in range(400):
                clear_collision_grid()
                mesh_to_grid_collision()
                p2g()
                grid_op()
                g2p()
                apply_kinematic_attachment()

            # 3. Render frame (placeholder - need actual rendering)
            rendered_frame = render_cloth_frame()
            frames.append(rendered_frame)

        # 4. Convert to PyTorch tensor (no gradients yet)
        video_np = np.stack(frames, axis=0)  # (T, H, W, 3)
        video_torch = torch.from_numpy(video_np).cuda()
        video_torch = video_torch.permute(3, 0, 1, 2).unsqueeze(0)  # (1, 3, T, H, W)

        return video_torch


class FiniteDifferenceGrad(torch.autograd.Function):
    """Custom autograd function with finite difference gradients"""

    @staticmethod
    def forward(ctx, params_tensor, simulator):
        """Forward: run simulation"""
        # Extract parameters
        young_modulus = params_tensor[0].item()
        poisson_ratio = params_tensor[1].item()
        # ... etc

        # Run Taichi simulation
        video = simulator.simulate_and_render(
            young_modulus, poisson_ratio, ...
        )

        # Save for backward
        ctx.save_for_backward(params_tensor)
        ctx.simulator = simulator

        return video

    @staticmethod
    def backward(ctx, grad_output):
        """Backward: compute gradients via finite differences"""
        params_tensor, = ctx.saved_tensors
        simulator = ctx.simulator

        epsilon = 1e-4
        n_params = params_tensor.shape[0]

        # Compute gradient for each parameter
        param_grads = torch.zeros_like(params_tensor)

        for i in range(n_params):
            # Perturb parameter
            params_plus = params_tensor.clone()
            params_plus[i] += epsilon

            params_minus = params_tensor.clone()
            params_minus[i] -= epsilon

            # Forward passes
            video_plus = FiniteDifferenceGrad.apply(params_plus, simulator)
            video_minus = FiniteDifferenceGrad.apply(params_minus, simulator)

            # Central difference
            grad_video = (video_plus - video_minus) / (2 * epsilon)

            # Chain rule: grad_param = grad_output * grad_video
            param_grads[i] = (grad_output * grad_video).sum()

        return param_grads, None


# Training loop
def train_with_taichi():
    # Initialize
    diffusion_model = create_video_diffusion_model(device='cuda', fp16=True)
    scheduler = DiffusionScheduler(timesteps=1000, device='cuda')
    simulator = TaichiMPMSimulator()

    # Trainable parameters (PyTorch tensors)
    mpm_params = torch.tensor(
        [100.0, 0.3, 500.0, 500.0, 1.0, 0.5, 0.999],  # Initial values
        requires_grad=True,
        device='cuda'
    )

    optimizer = torch.optim.Adam([mpm_params], lr=1e-3)

    for epoch in range(num_epochs):
        optimizer.zero_grad()

        # Forward: Taichi simulation (wrapped in autograd)
        video = FiniteDifferenceGrad.apply(mpm_params, simulator)

        # Add noise
        video_norm = normalize_video(video)
        timesteps = torch.randint(0, 1000, (1,), device='cuda')
        noise = torch.randn_like(video_norm)
        noisy_video = scheduler.q_sample(video_norm, timesteps, noise)

        # Diffusion model
        with torch.no_grad():  # Frozen
            predicted_noise = diffusion_model(noisy_video, timesteps)

        # Loss
        loss = F.mse_loss(predicted_noise, noise)

        # Backward: finite differences for MPM, autograd for rest
        loss.backward()

        # Update
        optimizer.step()
```

---

## 📊 **Comparison of Integration Methods**

| Method | Speed | Ease | Differentiable | Memory | Best For |
|--------|-------|------|----------------|--------|----------|
| **Taichi Bridge** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ❌ | ⭐⭐⭐⭐⭐ | Forward pass only |
| **Differentiable Taichi** | ⭐⭐⭐⭐ | ⭐⭐⭐ | ✅ (limited) | ⭐⭐⭐⭐ | Simple gradients |
| **Finite Difference** | ⭐⭐ | ⭐⭐⭐⭐⭐ | ✅ | ⭐⭐ | Few parameters |
| **Pure PyTorch** | ⭐ | ⭐⭐ | ✅ | ⭐ | Research, debugging |

---

## 🔧 **Implementation Steps**

### **Phase 1: Add Taichi → PyTorch Conversion (Easy)**

Modify `mpm_cloth_v27.py`:

```python
import torch

def get_cloth_positions_torch():
    """Export cloth positions to PyTorch"""
    positions_np = x.to_numpy()[:n_particles[None]]
    positions_torch = torch.from_numpy(positions_np).cuda()
    return positions_torch

def set_mpm_parameters_from_torch(params_torch):
    """Set MPM parameters from PyTorch tensor"""
    global YOUNG_MODULUS, POISSON_RATIO, SHEAR_STIFFNESS

    params = params_torch.detach().cpu().numpy()
    YOUNG_MODULUS = float(params[0])
    POISSON_RATIO = float(params[1])
    SHEAR_STIFFNESS = float(params[2])
    # ... etc
```

### **Phase 2: Add Rendering (Medium)**

Need differentiable rendering of cloth mesh:

**Option A: PyTorch3D**
```python
import pytorch3d
from pytorch3d.renderer import MeshRenderer, RasterizationSettings

def render_cloth_pytorch3d(vertices, faces):
    """Render cloth mesh to image"""
    mesh = Meshes(verts=[vertices], faces=[faces])
    images = renderer(mesh)
    return images  # (1, H, W, 3) with gradients
```

**Option B: nvdiffrast (NVIDIA)**
```python
import nvdiffrast.torch as dr

def render_cloth_nvdiffrast(vertices, faces):
    """Fast differentiable rendering"""
    # GPU-accelerated rasterization
    rast, _ = dr.rasterize(glctx, pos_clip, faces)
    color, _ = dr.interpolate(vertex_colors, rast, faces)
    return color
```

### **Phase 3: Connect to Phase 3 Training (Hard)**

Replace `DummyMPMSimulator` in `train.py`:

```python
from taichi_pytorch_bridge import TaichiMPMSimulator, FiniteDifferenceGrad

# In train.py, replace:
# simulator = DummyMPMSimulator(device=device)

# With:
simulator = TaichiMPMSimulator(device=device)
simulator.load_cloth_mesh("data/tshirt-sim.obj")
simulator.load_body_sequence(smplx_frames)
```

---

## 🚨 **Challenges & Solutions**

### **Challenge 1: Taichi Not Differentiable**

**Problem**: Taichi kernels don't track PyTorch gradients

**Solutions**:
1. ✅ Use finite differences (slow but works)
2. ✅ Rewrite critical parts in PyTorch
3. ✅ Use Taichi autodiff + manual bridging

### **Challenge 2: Rendering Bottleneck**

**Problem**: Need to render 8 frames per iteration

**Solutions**:
1. ✅ Use nvdiffrast (GPU-accelerated, differentiable)
2. ✅ Lower resolution (64×64 sufficient for diffusion)
3. ✅ Cache body rendering (only cloth changes)

### **Challenge 3: Memory for Gradients**

**Problem**: Finite differences needs 2N forward passes

**Solutions**:
1. ✅ Optimize parameters one at a time
2. ✅ Use smaller video (4 frames instead of 8)
3. ✅ Gradient checkpointing

---

## 📝 **Action Items**

To integrate your current Taichi MPM with Phase 3:

1. **Add PyTorch conversion functions** (1 hour)
   - `get_cloth_positions_torch()`
   - `set_parameters_from_torch()`

2. **Add rendering** (4-8 hours)
   - Choose renderer (PyTorch3D or nvdiffrast)
   - Implement `render_cloth_frame()`
   - Test differentiability

3. **Implement finite difference wrapper** (2-4 hours)
   - `FiniteDifferenceGrad` autograd function
   - Test gradient flow

4. **Replace DummyMPMSimulator** (2 hours)
   - Connect to actual Taichi code
   - Verify training loop works

5. **Optimize performance** (ongoing)
   - Profile bottlenecks
   - Reduce resolution if needed
   - Parallelize simulations

**Total estimated time**: 10-20 hours

---

## 🎯 **Summary**

| Question | Answer |
|----------|--------|
| **Runs on CPU or GPU?** | ✅ **GPU (CUDA)** - `ti.init(arch=ti.cuda)` |
| **Implemented in Taichi?** | ✅ **YES** - All kernels use `@ti.kernel` |
| **Integrated with PyTorch?** | ❌ **NO** - Currently standalone |
| **Can it be integrated?** | ✅ **YES** - Multiple methods available |
| **Recommended method?** | **Taichi + Finite Difference** for Phase 3 |

**Next step**: Implement `TaichiMPMSimulator` wrapper in Phase 3 to replace `DummyMPMSimulator`.
