# ─── Compiler ─────────────────────────────────────────────────────────────────
CXX = g++

# Base flags used by all targets
BASE_FLAGS = -fopenmp -mavx2 -Iinclude

# Separate flag sets per task:
#   task1/2/3 use -O2 to keep benchmark comparisons fair
#   optimized_final uses -O3 -march=native -mfma for the full optimisation stack
FLAGS_O2   = -O2 $(BASE_FLAGS)
FLAGS_O3   = -O3 -march=native -mfma $(BASE_FLAGS)

# Optional OpenCL flags (for opencl_gpu target)
OPENCL_CFLAGS = $(shell pkg-config --cflags OpenCL 2>/dev/null)
OPENCL_LIBS   = $(shell pkg-config --libs   OpenCL 2>/dev/null)
ifeq ($(strip $(OPENCL_LIBS)),)
  OPENCL_LIBS = -lOpenCL
endif

# ─── Targets ──────────────────────────────────────────────────────────────────
.PHONY: all sequential baseline omp_thread_local soa_layout simd_argmin \
        optimized_final mpi_hybrid opencl_gpu \
        run run_mpi run_final run_opencl clean help

all: sequential baseline omp_thread_local soa_layout simd_argmin \
     optimized_final mpi_hybrid opencl_gpu

# Sequential baseline (original Sestini implementation)
sequential: original_code/Parallel-K-Means-master/main_sequential.cpp
	$(CXX) $(FLAGS_O2) -o sequential $<

# Parallel baseline (original — atomic accumulation version)
baseline: original_code/Parallel-K-Means-master/main_parallel.cpp
	$(CXX) $(FLAGS_O2) -o baseline $<

# Task 1: thread-local accumulators (eliminates atomic contention)
omp_thread_local: src/omp_thread_local.cpp include/Cluster.h include/Point.h
	$(CXX) $(FLAGS_O2) -o omp_thread_local $<

# Task 2: Struct-of-Arrays layout + sqrt elimination
soa_layout: src/soa_layout.cpp include/Cluster.h
	$(CXX) $(FLAGS_O2) -o soa_layout $<

# Task 3: SIMD argmin / register-resident inner loop
simd_argmin: src/simd_argmin.cpp include/Cluster.h
	$(CXX) $(FLAGS_O2) -o simd_argmin $<

# Final: K-means++, epsilon convergence, FMA, -O3 -march=native
optimized_final: src/optimized_final.cpp include/Cluster_final.h
	$(CXX) $(FLAGS_O3) -o optimized_final $<

# MPI hybrid (per-rank OpenMP; kept at -O2 for fair comparison with baseline)
mpi_hybrid: src/mpi_hybrid.cpp include/Cluster_final.h
	mpic++ $(FLAGS_O2) -o mpi_hybrid $<

# OpenCL GPU experimental path
opencl_gpu: src/opencl/main_opencl.cpp src/opencl/kmeans_assign.cl
	$(CXX) -O3 -fopenmp $(OPENCL_CFLAGS) -o opencl_gpu $< $(OPENCL_LIBS)

# ─── Run experiments ──────────────────────────────────────────────────────────
# Run all CPU/OpenMP variants across 1/2/4/8 threads
run:
	for T in 1 2 4 8; do \
		echo "--- $$T threads ---"; \
		OMP_NUM_THREADS=$$T ./baseline; \
		OMP_NUM_THREADS=$$T ./omp_thread_local; \
		OMP_NUM_THREADS=$$T ./soa_layout; \
		OMP_NUM_THREADS=$$T ./simd_argmin; \
		OMP_NUM_THREADS=$$T ./optimized_final; \
	done

# Run MPI version across 1/2/4/8 ranks
run_mpi:
	for R in 1 2 4 8; do \
		echo "--- $$R MPI ranks ---"; \
		mpirun -np $$R ./mpi_hybrid; \
	done

# Quick benchmark: sequential vs fully-optimised across thread counts
run_final:
	for T in 1 2 4 8; do \
		echo "--- $$T threads ---"; \
		OMP_NUM_THREADS=$$T ./sequential; \
		OMP_NUM_THREADS=$$T ./optimized_final; \
	done

# Run OpenCL experiment (override defaults via NPOINTS/NCLUSTERS/MAX_ITERS)
run_opencl: opencl_gpu
	./opencl_gpu $(NPOINTS) $(NCLUSTERS) $(MAX_ITERS)

# ─── Clean ────────────────────────────────────────────────────────────────────
clean:
	rm -f sequential baseline omp_thread_local soa_layout simd_argmin \
	      optimized_final mpi_hybrid opencl_gpu

# ─── Help ─────────────────────────────────────────────────────────────────────
help:
	@echo ""
	@echo "Usage: make [target]"
	@echo ""
	@echo "Build targets:"
	@echo "  all              Build all targets (default)"
	@echo "  sequential       Original sequential baseline"
	@echo "  baseline         Original parallel baseline (atomics)"
	@echo "  omp_thread_local Task 1 – thread-local accumulators"
	@echo "  soa_layout       Task 2 – Struct-of-Arrays + sqrt elimination"
	@echo "  simd_argmin      Task 3 – SIMD argmin"
	@echo "  optimized_final  Final – K-means++, FMA, -O3 -march=native"
	@echo "  mpi_hybrid       MPI hybrid (requires Open MPI)"
	@echo "  opencl_gpu       OpenCL GPU path (requires OpenCL ICD)"
	@echo ""
	@echo "Run targets:"
	@echo "  run              All CPU variants across 1/2/4/8 threads"
	@echo "  run_mpi          MPI version across 1/2/4/8 ranks"
	@echo "  run_final        Sequential vs optimized_final"
	@echo "  run_opencl       OpenCL experiment (override via NPOINTS/NCLUSTERS/MAX_ITERS)"
	@echo ""
	@echo "  clean            Remove all built binaries"
	@echo ""
