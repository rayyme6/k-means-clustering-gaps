# K-Means Clustering — Parallel Optimisation Study

A progressive optimisation of K-Means clustering in C++, exploring OpenMP, SIMD, MPI, and OpenCL parallelism strategies. Each implementation introduces one well-defined technique so its isolated impact on performance can be measured precisely.

**Problem size:** 500 000 points · 20 clusters · 20 iterations  
**Platform:** 8-core x86-64 Linux · `g++` with `-O2 -fopenmp -mavx2`

---

## Results at a Glance

| Rank | Implementation | 1 Thread | 8 Threads | Notes |
|:---:|---|:---:|:---:|---|
| 🏆 | **Task 3 — SIMD argmin** | **3.452×** | 2.366× | Best single-thread |
| 🥈 | **Task 1 — Thread-local** | 1.014× | **2.423×** | Best multi-thread |
| 🥉 | **Task 2 — SoA layout** | 1.119× | 1.732× | Good memory locality |
| — | Sequential baseline | 1.000× | — | Reference |
| ❌ | OpenMP baseline (atomics) | 0.957× | 0.418× | Degrades under load |
| ❌ | MPI hybrid | — | 0.774× (2R) | Not suited to shared memory |

See [`data/comprehensive_benchmark_data.csv`](data/comprehensive_benchmark_data.csv) for raw timings and [`docs/EXECUTIVE_SUMMARY.md`](docs/EXECUTIVE_SUMMARY.md) for the full analysis.

---

## Repository Layout

```
.
├── README.md                        ← You are here
├── Makefile                         ← Build & run all targets
│
├── include/
│   ├── Point.h                      ← 2-D point struct
│   ├── Cluster.h                    ← Cluster struct (tasks 1–3)
│   └── Cluster_final.h              ← Extended cluster struct (final + MPI)
│
├── src/
│   ├── omp_thread_local.cpp         ← Task 1: thread-local accumulators
│   ├── soa_layout.cpp               ← Task 2: Struct-of-Arrays + sqrt elimination
│   ├── simd_argmin.cpp              ← Task 3: SIMD argmin inner loop
│   ├── optimized_final.cpp          ← Final: K-means++, FMA, -O3 -march=native
│   ├── mpi_hybrid.cpp               ← MPI + per-rank OpenMP hybrid
│   └── opencl/
│       ├── main_opencl.cpp          ← OpenCL host code + CPU reduction
│       └── kmeans_assign.cl         ← GPU kernel: nearest-cluster assignment
│
├── data/
│   ├── benchmark_data.csv           ← MPI vs OpenMP baseline timings
│   └── comprehensive_benchmark_data.csv  ← Full multi-task benchmark table
│
├── docs/
│   ├── EXECUTIVE_SUMMARY.md         ← High-level findings & recommendations
│   ├── BENCHMARK_RESULTS.md         ← Detailed MPI benchmark analysis
│   ├── COMPREHENSIVE_BENCHMARK_ANALYSIS.md  ← Raw measurements across all tasks
│   ├── TECHNICAL_REFERENCE.md       ← Code-level explanation of each optimisation
│   ├── OPTIMIZATION_PROGRESSION_REPORT.md  ← Progression summary
│   └── presentations/               ← Course slide decks and reports (PDF/PPTX)
│
└── original_code/
    └── Parallel-K-Means-master/     ← Unmodified Sestini reference implementation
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
# Build everything
make all

# Or build individual targets
make omp_thread_local     # Task 1
make soa_layout           # Task 2
make simd_argmin          # Task 3
make optimized_final      # Final optimised version
make mpi_hybrid           # MPI + OpenMP hybrid
make opencl_gpu           # OpenCL GPU path
```

### Run

```bash
# All CPU/OpenMP variants across 1, 2, 4, 8 threads
make run

# MPI version across 1, 2, 4, 8 ranks
make run_mpi

# Quick comparison: sequential vs fully-optimised
make run_final

# OpenCL (defaults: 500000 points, 20 clusters, 20 iterations)
make run_opencl
# Override defaults:
make run_opencl NPOINTS=1000000 NCLUSTERS=50 MAX_ITERS=30
```

```bash
make help    # Print all available targets
make clean   # Remove binaries
```

---

## Optimisation Walkthrough

### Baseline — Atomic accumulation (`original_code/`)

The reference implementation parallelises the assignment loop with `#pragma omp parallel for` but accumulates centroid updates via `#pragma omp atomic`. Every write to a shared centroid is serialised, causing severe contention at 8 threads (0.418× speedup — worse than sequential).

### Task 1 — Thread-local accumulators (`src/omp_thread_local.cpp`)

Each thread maintains its own private accumulator arrays. A single short `#pragma omp critical` section merges them after the main loop. Eliminates all atomic operations from the hot path.

**Result:** 2.423× at 8 threads — best multi-thread result.

### Task 2 — Struct-of-Arrays + sqrt elimination (`src/soa_layout.cpp`)

Converts `vector<Point>` (Array-of-Structs) to separate `x[]` / `y[]` / `cluster_id[]` arrays. Sequential access patterns improve cache utilisation and enable auto-vectorisation. The `sqrt` in distance computation is also removed: since `sqrt` is monotonic, comparing squared distances is equivalent and saves ~20–40 cycles per point-cluster pair (10 M eliminations per run).

**Result:** 1.732× at 8 threads.

### Task 3 — SIMD argmin (`src/simd_argmin.cpp`)

Restructures the inner nearest-cluster loop so the compiler can emit AVX2 SIMD instructions for the argmin reduction. Store-to-load hazards are eliminated by keeping the running minimum in a register rather than round-tripping through memory.

**Result:** 3.452× at 1 thread — best single-thread result overall.

### Final — Full optimisation stack (`src/optimized_final.cpp`)

Combines all of the above with:
- **K-means++ initialisation** — smarter centroid seeding reduces iterations to convergence.
- **Epsilon-based convergence** — stops early when centroid movement falls below `1e-2`.
- **`-O3 -march=native -mfma`** — exposes FMA and native ISA extensions.

### MPI Hybrid (`src/mpi_hybrid.cpp`)

Scatters point data across MPI ranks, each of which runs a per-rank OpenMP reduction. Demonstrates excellent scaling on multi-node clusters (1.911× at 4 ranks vs sequential on distributed hardware) but is not competitive on a single shared-memory machine due to MPI initialisation overhead.

### OpenCL GPU (`src/opencl/`)

Experimental path that offloads the expensive assignment kernel to a GPU via OpenCL. The CPU handles the centroid-update reduction with thread-local OpenMP. Falls back to a CPU OpenCL device if no GPU is available. See [`src/opencl/`](src/opencl/) for environment variable overrides.

---

## Key Findings

- **Atomic operations are the primary bottleneck** in the baseline — removing them (Task 1) yields the largest multi-thread gain.
- **SIMD/register-resident computation** (Task 3) dominates at single-thread throughput.
- **MPI is the wrong tool for shared-memory machines** — use OpenMP instead.
- Algorithmic improvements (K-means++ seeding, early stopping) compound the hardware-level optimisations in the final build.

For the full breakdown see [`docs/EXECUTIVE_SUMMARY.md`](docs/EXECUTIVE_SUMMARY.md) and [`docs/TECHNICAL_REFERENCE.md`](docs/TECHNICAL_REFERENCE.md).

---

## Original Reference Implementation

The unmodified Sestini K-Means implementation is preserved in [`original_code/Parallel-K-Means-master/`](original_code/Parallel-K-Means-master/) along with its own README and CMakeLists. All optimisations in `src/` were derived from this codebase.

---

## License

The original reference code is distributed under its own license (see [`original_code/Parallel-K-Means-master/LICENSE`](original_code/Parallel-K-Means-master/LICENSE)). Optimised source files in `src/` are course project work — contact the authors for terms.
