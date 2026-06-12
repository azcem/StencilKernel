# 3D Stencil CUDA Kernels

A progressive optimization study of a 7-point 3D stencil computation on the GPU, implementing four kernel variants from a naive global-memory baseline up to a register-tiled thread-coarsening kernel. Benchmarked on an NVIDIA T4 (Google Colab).

---

## The Problem

A 7-point stencil computes each output voxel as a weighted sum of its six face-adjacent neighbors and itself:

```
out[i][j][k] = c0·in[i][j][k]
             + c1·in[i][j][k-1]  + c2·in[i][j][k+1]
             + c3·in[i][j-1][k]  + c4·in[i][j+1][k]
             + c5·in[i-1][j][k]  + c6·in[i+1][j][k]
```

This pattern appears in finite-difference solvers for PDEs (heat diffusion, wave equations, Laplace/Poisson), image processing, and numerical simulation. It is heavily **memory-bandwidth-bound**: 7 loads per output element with minimal arithmetic, making it a canonical case for GPU memory hierarchy optimization.

---

## Kernel Variants

### 1. Basic (`stencil_kernel`)
Straightforward global memory implementation. Each thread computes one output voxel with 7 independent global loads — no data reuse across threads.

- Block: `8×8×8` threads
- Grid: `⌈N/8⌉³` blocks

### 2. Shared Memory (`stencil_kernel_shared`)
Loads an `IN_TILE_DIM³` input tile into shared memory before computing. Threads on tile boundaries load halo elements that are reused by their neighbors, reducing global memory traffic significantly.

- Each block produces `OUT_TILE_DIM³ = 6³` output elements
- Halo loading requires boundary checks on all six faces

### 3. Thread Coarsening (`stencil_kernel_thread_coarsening`)
Collapses the z-dimension into a per-thread loop. Each thread processes a full column of voxels along z, sliding three 2D shared memory planes (`inPrev`, `inCurr`, `inNext`) through the volume. This eliminates redundant reloads of xy-plane data across z-iterations and reduces block launch overhead.

- Block: `8×8×1` threads (z handled by loop)
- Two `__syncthreads()` per z-step: one after loading `inNext`, one before advancing the planes

### 4. Register Tiling (`stencil_kernel_thread_coarsening_register_tiling`)
Builds on thread coarsening by moving the z-neighbor values (`inPrev`, `inNext`) into **registers** rather than shared memory. Since no other thread in the block needs a thread's z-neighbors, shared memory is wasted capacity for them. Registers have zero-latency access and free up shared memory bandwidth for the xy-plane tile.

- `inPrev` and `inNext` live in per-thread registers
- Only `inCurr_s` (the current xy-plane) stays in shared memory for lateral neighbor access

---

## Results

Benchmarked on N=256 (16M voxels, ~64 MB input):

| Kernel | Duration | vs Baseline |
|---|---|---|
| Basic | 1.65 ms | — |
| Shared memory | 0.98 ms | −40.7% |
| Thread coarsening | 0.84 ms | −49.4% |
| Register tiling | 0.60 ms | **−63.5%** |

<img width="601" height="187" alt="image" src="https://github.com/user-attachments/assets/ea723994-d6d0-4188-a7e0-3cf42b1e44b5" />


The 2.75× end-to-end speedup is achieved entirely through memory hierarchy exploitation — no algorithmic changes.

---

## Key Concepts Demonstrated

- **Shared memory tiling** for spatial data reuse in 3D stencils
- **Thread coarsening** to amortize block overhead and reduce redundant plane reloads
- **Register tiling** to push per-thread private data out of shared memory
- **Halo/ghost cell handling** for boundary-correct tiling
- **Occupancy analysis**: the 2D block in coarsening variants (64 threads vs 512) allows more concurrent blocks per SM, compounding the memory savings

---

## Project Structure

```
.
├── kernels.cu          # All four kernel implementations
├── main.cu             # Host code: launch, time, and verify all kernels
└── utils.cpp           # Input generation and output comparison helpers
```

---

## Build & Run

Requires CUDA 11+ and a CUDA-capable GPU (sm_70+ recommended).

```bash
nvcc main.cu -o stencil
./stencil
```

For profiling with Nsight Systems:

```bash
ncu --config-file off --export "./NVIDIA Nsight Compute" --force-overwrite --set full stencil
```

---

## Parameters

Defined in `kernels.cu`:

| Constant | Value | Meaning |
|---|---|---|
| `IN_TILE_DIM` | 8 | Shared memory tile edge length (includes halo) |
| `OUT_TILE_DIM` | 6 | Computed output tile edge length (`IN_TILE_DIM - 2`) |

---

## References

- Hwu, Kirk, Hajj — *Programming Massively Parallel Processors*, 5th ed. (Chapter on stencil computation)
- NVIDIA Nsight Systems for kernel profiling
