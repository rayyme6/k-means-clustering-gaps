# Task 5: OpenCL (GPU) Experimental K-Means

This folder contains an experimental OpenCL path that offloads the expensive point-to-centroid assignment to a GPU (or OpenCL CPU device fallback).

## What is implemented

- Data layout: Struct of Arrays (`x[]`, `y[]`, `cluster_id[]`)
- Initialization: K-means++ (same spirit as your final OpenMP version)
- GPU offload: distance + nearest-cluster assignment (`kmeans_assign.cl`)
- CPU reduction: thread-local OpenMP reduction to update cluster centroids
- Convergence: epsilon-based centroid movement (`1e-2`)

## Files

- `main_opencl.cpp`: OpenCL host code + CPU reduction/update loop
- `kmeans_assign.cl`: OpenCL kernel for nearest-cluster assignment

## Build (from repo root)

```bash
make task5_opencl
```

If `pkg-config` for OpenCL is available it is used automatically. Otherwise the build falls back to `-lOpenCL`.

## Run

```bash
./task5_opencl
```

Optional arguments:

```bash
./task5_opencl <num_points> <num_clusters> <max_iterations>
```

Defaults: `500000 20 20`

## Useful environment variables

- `CL_PLATFORM_INDEX`: force a platform index
- `CL_DEVICE_INDEX`: force a device index within selected platform
- `CL_LOCAL_SIZE`: work-group size (default: `256`)
- `NPOINTS`, `NCLUSTERS`, `MAX_ITERS`: defaults if CLI args are omitted

## Notes for MX130 / low-end GPUs

- Works best with recent NVIDIA driver + OpenCL ICD installed.
- If GPU OpenCL is unavailable, it may fall back to a CPU OpenCL device.
- This path is experimental and intended to be portable for testing on stronger GPUs.
