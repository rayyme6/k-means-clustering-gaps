<p align="center"><img src="docs/assets/portfolio-banner.svg" alt="Parallel K-Means — HIGH-PERFORMANCE COMPUTING" width="100%"></p>

# K-Means Clustering — Progressive Parallelisation

**FAST NUCES — Parallel and Distributed Computing, Spring 2025**  
Mohammad Saeed (23I-0777) · Rayyan Waqar (23I-0531)

A five-stage optimisation of a C++ K-Means implementation, progressing from a
serial baseline through OpenMP, AVX2 SIMD, MPI, and OpenCL. Each stage introduces
one well-defined technique so its isolated contribution can be measured.

**Dataset:** 500,000 2-D points · 20 clusters · up to 20 iterations  
**Hardware:** Intel Core i7-4720HQ (4C/8T, Haswell, AVX2) · NVIDIA GeForce GTX 960M

---

## Results at a Glance

All speedups are relative to the single-threaded sequential baseline (0.0449 s/iter).

| Task | Description | Best config | s/iter | Speedup |
|---|---|:---:|:---:|:---:|
| Sequential | Single-threaded reference | 1T | 0.04487 | 1.00× |
| Sestini baseline | AoS layout + atomic OpenMP | 8T | 0.04692 | 0.96× |
| **Task 1** | Thread-local accumulators | 2T | 0.04574 | 0.98× |
| **Task 2** | Struct-of-Arrays + sqrt elimination | 1T | 0.02160 | **2.08×** |
| **Task 3** | AVX2 SIMD + register argmin | 4T | 0.01075 | **4.17×** |
| **Final** | Task 3 + O3 + FMA + K-means++ | 1T | 0.00727 | **6.17×** |
| Task 4 | MPI + OpenMP hybrid | 2 ranks | 0.024 | 1.89× † |
| Task 5 | OpenCL GPU (GTX 960M) | — | 0.0250 | 1.80× |

† MPI speedup is relative to the 1-rank MPI run (0.045 s/iter), not the sequential baseline.

The central lesson: **architectural and algorithmic changes outpaced raw thread count**.
The largest single gain came from switching data layout (Task 2), not from adding threads.

---

## Repository Layout

```
.
├── README.md                         ← You are here
├── Makefile                          ← Build & run all targets
│
├── include/
│   ├── Point.h                       ← 2-D point struct
│   ├── Cluster.h                     ← Cluster struct (tasks 1–3)
│   └── Cluster_final.h               ← Extended cluster struct (final + MPI)
│
├── src/
│   ├── omp_thread_local.cpp          ← Task 1: thread-local accumulators
│   ├── soa_layout.cpp                ← Task 2: SoA layout + sqrt elimination
│   ├── simd_argmin.cpp               ← Task 3: AVX2 SIMD + register-resident argmin
│   ├── optimized_final.cpp           ← Final: Task 3 + O3 + FMA + K-means++
│   ├── mpi_hybrid.cpp                ← Task 4: MPI + per-rank OpenMP hybrid
│   └── opencl/
│       ├── main_opencl.cpp           ← Task 5: OpenCL host code + CPU reduction
│       └── kmeans_assign.cl          ← GPU kernel: nearest-cluster assignment
│
├── data/
│   ├── benchmark_data.csv            ← MPI vs OpenMP baseline timings
│   └── comprehensive_benchmark_data.csv   ← Full multi-task benchmark table
│
├── docs/
│   ├── EXECUTIVE_SUMMARY.md          ← High-level findings & recommendations
│   ├── BENCHMARK_RESULTS.md          ← Detailed MPI benchmark analysis
│   ├── COMPREHENSIVE_BENCHMARK_ANALYSIS.md
│   ├── TECHNICAL_REFERENCE.md        ← Code-level explanation of each optimisation
│   ├── OPTIMIZATION_PROGRESSION_REPORT.md
│   └── presentations/                ← Course slide decks and reports (PDF/PPTX)
│
└── original_code/
    └── Parallel-K-Means-master/      ← Unmodified Sestini reference implementation
```

---

## Quick Start

### Prerequisites

| Dependency | Required for |
|---|---|
| `g++` ≥ 9, `-fopenmp`, `-mavx2` | All CPU targets |
| Open MPI (`mpic++`) | `mpi_hybrid` |
| OpenCL ICD + headers | `opencl_gpu` |

### Build

```bash
make all                  # Build every target

make sequential           # Original sequential baseline
make baseline             # Sestini parallel baseline (atomics)
make omp_thread_local     # Task 1
make soa_layout           # Task 2
make simd_argmin          # Task 3
make optimized_final      # Final (Task 3 + O3 + FMA + K-means++)
make mpi_hybrid           # Task 4 — requires Open MPI
make opencl_gpu           # Task 5 — requires OpenCL ICD
```

### Run

```bash
make run          # All OpenMP variants across 1/2/4/8 threads
make run_mpi      # MPI version across 1/2/4/8 ranks
make run_final    # Quick comparison: sequential vs optimized_final
make run_opencl   # OpenCL with defaults (500000 pts, 20 clusters, 20 iters)

# Override OpenCL problem size:
make run_opencl NPOINTS=1000000 NCLUSTERS=50 MAX_ITERS=30

make help         # Print all targets
make clean        # Remove binaries
```

---

## Optimisation Walkthrough

### Baseline — Atomic accumulation (`original_code/`)

The Sestini baseline parallelises the assignment loop with `#pragma omp parallel for`
but writes centroid updates through `#pragma omp atomic`. With 500,000 points and
20 clusters, every thread serialises on the same accumulator — adding more threads
actively degrades performance:

| Threads | s/iter | Speedup |
|:---:|:---:|:---:|
| 1 | 0.04692 | 0.96× |
| 2 | 0.07742 | 0.58× |
| 4 | 0.10598 | 0.42× |
| 8 | 0.10527 | 0.43× |

---

### Task 1 — Thread-local accumulators (`src/omp_thread_local.cpp`)

Each of the T threads writes to its own private row in a `T × K` accumulator array,
completely eliminating contention from the hot loop. A serial reduction (T × K = 160
iterations for T=8, K=20) merges rows after the parallel section.

**Effect:** Stops the performance regression. Execution time no longer increases with
thread count; 8-thread runs are consistently faster than 1-thread runs.

| Threads | Sestini | Task 1 | Improvement |
|:---:|:---:|:---:|:---:|
| 1 | 0.04692 | 0.05678 | −21% |
| 2 | 0.07742 | 0.04574 | +41% |
| 4 | 0.10598 | 0.06295 | +41% |
| 8 | 0.10527 | 0.05733 | +46% |

---

### Task 2 — Struct-of-Arrays + sqrt elimination (`src/soa_layout.cpp`)

Two independent changes, both purely structural:

**SoA layout:** Replaces `vector<Point>` (interleaved `x | y | cluster_id`, ~24 bytes/
point, ~3 points per cache line) with separate `x[]` and `y[]` arrays. The distance loop
now accesses contiguous doubles: one cache line holds 8 x-values and the hardware
prefetcher saturates bandwidth with a stride-1 pattern. Centroid coordinates are
snapshotted into compact `cx[K]` / `cy[K]` flat arrays (160 bytes for K=20) that stay
resident in L1 throughout the inner loop.

**sqrt elimination:** Since √· is monotonically increasing, `argmin(dist²)` gives the
same winner as `argmin(dist)`. This removes 10 million `sqrt` and `pow` calls per
iteration, replacing them with two multiply-adds.

**Effect:** Task 2 is the first version to beat sequential at *every* thread count —
achieved at 1 thread with no additional parallelism, purely from data layout and
arithmetic changes.

| Threads | Sequential | Task 1 | Task 2 | T2 vs. T1 |
|:---:|:---:|:---:|:---:|:---:|
| 1 | 0.04487 | 0.05678 | 0.02160 | 2.63× |
| 2 | 0.04487 | 0.04574 | 0.02510 | 1.82× |
| 4 | 0.04487 | 0.06295 | 0.02573 | 2.45× |
| 8 | 0.04487 | 0.05733 | 0.02922 | 1.96× |

The 8-thread result is weakest: all threads simultaneously stream `x[]` and `y[]`,
saturating the memory bus — a classic memory-bandwidth scalability wall.

---

### Task 3 — AVX2 SIMD distance computation (`src/simd_argmin.cpp`)

The inner distance loop is restructured for AVX2: the outer loop steps by 4 (`i += 4`),
loading 4 consecutive x-coordinates into a `__m256d` register. For each cluster j, the
centroid is broadcast to all 4 lanes with `_mm256_set1_pd`, and all arithmetic uses
vectorised intrinsics — computing (xi − cx,j)² + (yi − cy,j)² for 4 points in 5
instructions versus 20 scalar instructions.

A critical fix was keeping the argmin state entirely in registers. The naive approach
spills `min_dist` to memory inside the cluster loop, creating store-to-load forwarding
stalls of 5–10 cycles each — 2.5 million occurrences per iteration at N=500,000, K=20.
Using `_mm256_blendv_pd` for branchless per-lane updates and issuing a single
`_mm256_storeu_pd` per group of 4 points (after the cluster loop) eliminates this.

A scalar tail handles the last `N mod 4` points without reading past array bounds.

**Effect:** Near-theoretical 4× SIMD throughput at 1 thread; 8-thread gains are
limited by memory bandwidth, which Task 3 now saturates sooner.

| Threads | Sequential | Task 2 | Task 3 | Speedup vs. seq |
|:---:|:---:|:---:|:---:|:---:|
| 1 | 0.04487 | 0.02160 | 0.00975 | **4.60×** |
| 2 | 0.04487 | 0.02510 | 0.01183 | 3.79× |
| 4 | 0.04487 | 0.02573 | 0.01075 | **4.17×** |
| 8 | 0.04487 | 0.02922 | 0.02572 | 1.75× |

---

### Final — Full optimisation stack (`src/optimized_final.cpp`)

Builds on Task 3 with three additional improvements, compiled at `-O3 -march=native`:

- **K-means++ initialisation** — probabilistic seeding places centroids far apart,
  reducing convergence from ~20 iterations to 3–5 in practice.
- **Epsilon convergence** (`|Δμ| < 1e-2`) — exits early once centroids stop moving,
  compounding the K-means++ gain.
- **FMA** (`_mm256_fmadd_pd`) — fuses multiply-add in the distance kernel, reducing
  the hot-loop instruction count by ~10–15%.

| Threads | Task 3 | Final | Speedup vs. sequential |
|:---:|:---:|:---:|:---:|
| 1 | 0.00975 | 0.00727 | **6.17×** |
| 2 | 0.01183 | 0.00753 | 5.96× |
| 4 | 0.01075 | 0.00974 | 4.61× |
| 8 | 0.02572 | 0.01933 | 2.32× |

---

### Task 4 — MPI + OpenMP hybrid (`src/mpi_hybrid.cpp`)

Points are partitioned into contiguous blocks and distributed with `MPI_Scatterv`.
Each rank runs the assignment loop under OpenMP, packs partial centroid sums into a
flat buffer, and reduces globally with `MPI_Reduce`. Rank 0 updates centroids, checks
epsilon convergence, then broadcasts updated centroids and the convergence flag via
`MPI_Bcast`. Communication payload per iteration is small (K=20 centroids, 40 doubles),
so network overhead is negligible relative to compute.

| Ranks | OMP threads/rank | s/iter | Total (s) | Speedup vs. 1-rank |
|:---:|:---:|:---:|:---:|:---:|
| 1 | 2 | 0.045 | 0.954 | 1.00× |
| 2 | 2 | 0.024 | 0.523 | **1.89×** |
| 4 | 8 | 0.064 | 1.377 | 0.70× |

2 ranks delivers near-linear scaling (1.89× ≈ theoretical 2×). The 4-rank result
regresses: 4 ranks × 8 threads/rank = 32 logical threads on a 4-core / 8-thread
machine, causing heavy context-switching and cache thrashing. MPI shines on
genuinely distributed hardware; it is not the right tool for a single shared-memory node.

---

### Task 5 — OpenCL GPU acceleration (`src/opencl/`)

The assignment kernel is offloaded to the GTX 960M (640 CUDA cores, 2 GB GDDR5)
via OpenCL 1.2. The host keeps the `PointCloud` in CPU memory; centroid positions are
uploaded each iteration, the kernel writes per-point cluster IDs and partial sums to
device memory, and the CPU performs the centroid-update reduction under OpenMP.

The primary bottleneck is host–device transfer: 500,000 double-precision points
(8 MB each for x and y). Using persistent device buffers (point data uploaded once)
and async enqueueing to overlap transfers with computation were key to reaching
competitive latency.

| Metric | Value |
|---|:---:|
| Platform | NVIDIA CUDA (GTX 960M, OpenCL 1.2) |
| Time per iteration | 0.0250 s |
| Total time (20 iters) | 0.5006 s |
| Speedup vs. sequential | 1.80× |

Performance matches the 2-rank MPI result. A higher-end GPU or a larger dataset
(where compute time dominates transfer cost) would improve this ratio significantly.

**Environment variable overrides:**

| Variable | Default | Effect |
|---|:---:|---|
| `CL_PLATFORM_INDEX` | auto | Force a specific OpenCL platform |
| `CL_DEVICE_INDEX` | auto | Force a specific device within the platform |
| `CL_LOCAL_SIZE` | 256 | Work-group size |
| `NPOINTS` | 500000 | Number of points (also via CLI arg) |
| `NCLUSTERS` | 20 | Number of clusters |
| `MAX_ITERS` | 20 | Maximum iterations |

---

## Key Findings

1. **Atomics were the worst offender.** The Sestini baseline is slower than sequential
   at every thread count — locks serialised more work than the threads parallelised.

2. **Memory layout dominates compute.** The AoS → SoA switch (Task 2) doubled
   single-thread throughput before any new parallelism — the single largest per-task gain.

3. **SIMD delivers near-theoretical throughput.** AVX2 vectorisation reached ~4×
   at 1 thread; eliminating the store-to-load forwarding stalls was critical to achieving it.

4. **MPI oversubscription is harmful.** Near-linear scaling at 2 ranks collapsed at
   4 ranks because total thread count exceeded available hardware parallelism.

5. **GPU speedup is transfer-bound at this scale.** The GTX 960M matched MPI-2R
   despite far more compute units — PCIe bandwidth was the limiting factor.

---

## Hardware

| Component | Details |
|---|---|
| CPU | Intel Core i7-4720HQ (Haswell, 4C/8T, 2.6–3.6 GHz) |
| ISA | x86-64, SSE4.2, AVX2, FMA3 |
| Cache | L1 32 KB / L2 256 KB / L3 6 MB |
| RAM | 8 GB DDR3L |
| GPU | NVIDIA GeForce GTX 960M (640 CUDA cores, 2 GB GDDR5) |
| OS | Ubuntu Linux (x86-64) |
| Compiler | `g++` · `-O2`/`-O3` · `-fopenmp` · `-mavx2` · `-mfma` |
| MPI | Open MPI |
| OpenCL | NVIDIA driver (OpenCL 1.2) |

---

## Original Reference Implementation

The unmodified Sestini implementation is preserved in
[`original_code/Parallel-K-Means-master/`](original_code/Parallel-K-Means-master/).
All optimised source files in `src/` were derived from this codebase.

---

## License

Original reference code: see [`original_code/Parallel-K-Means-master/LICENSE`](original_code/Parallel-K-Means-master/LICENSE).  
Optimised implementations in `src/`: FAST NUCES course project — contact the authors for terms.
