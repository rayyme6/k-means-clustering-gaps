# ─── Compiler ────────────────────────────────────────────────────────────────
CXX = g++

# Base flags used by all targets (add include dir)
BASE_FLAGS = -fopenmp -mavx2 -Iinclude

# CHANGE: separate flag sets per task
# task1/task2/task3 keep -O2 so benchmark comparisons are fair
# final gets -O3 -march=native -mfma for the full optimisation stack
FLAGS_O2   = -O2 $(BASE_FLAGS)
FLAGS_O3   = -O3 -march=native -mfma $(BASE_FLAGS)

# Optional OpenCL flags (for task5_opencl)
OPENCL_CFLAGS = $(shell pkg-config --cflags OpenCL 2>/dev/null)
OPENCL_LIBS = $(shell pkg-config --libs OpenCL 2>/dev/null)
ifeq ($(strip $(OPENCL_LIBS)),)
OPENCL_LIBS = -lOpenCL
endif

# ─── Targets ─────────────────────────────────────────────────────────────────
# Build CPU/OpenMP/MPI paths by default. OpenCL is optional via task5_opencl.
# Updated targets: clearer, semantic names
all: sequential baseline omp_thread_local soa_layout simd_argmin optimized_final mpi_hybrid opencl_gpu

# Sequential baseline (Sestini original)
sequential: original_code/Parallel-K-Means-master/main_sequential.cpp
	$(CXX) $(FLAGS_O2) -o sequential original_code/Parallel-K-Means-master/main_sequential.cpp

# Parallel baseline (Sestini original — atomic version)
# Parallel baseline (original)
baseline: original_code/Parallel-K-Means-master/main_parallel.cpp
	$(CXX) $(FLAGS_O2) -o baseline original_code/Parallel-K-Means-master/main_parallel.cpp

# Task 1: thread-local accumulators (eliminates atomic contention)
omp_thread_local: src/omp_thread_local.cpp include/Cluster.h include/Point.h
	$(CXX) $(FLAGS_O2) -o omp_thread_local src/omp_thread_local.cpp

# Task 2: Struct-of-Arrays layout + sqrt elimination
soa_layout: src/soa_layout.cpp include/Cluster.h
	$(CXX) $(FLAGS_O2) -o soa_layout src/soa_layout.cpp

# Task 3: SIMD argmin / register-resident inner loop
simd_argmin: src/simd_argmin.cpp include/Cluster.h
	$(CXX) $(FLAGS_O2) -o simd_argmin src/simd_argmin.cpp

# CHANGE: Final — K-means++, epsilon convergence, FMA, -O3, dynamic scheduling
# Uses FLAGS_O3 because -mfma and -march=native are required for this target
# Final optimized version
optimized_final: src/optimized_final.cpp include/Cluster_final.h
	$(CXX) $(FLAGS_O3) -o optimized_final src/optimized_final.cpp

# MPI Hybrid target
# Keep the MPI build aligned with the baseline optimization level for fair comparison.
# MPI Hybrid target
# Keep the MPI build aligned with the baseline optimization level for fair comparison.
mpi_hybrid: src/mpi_hybrid.cpp include/Cluster_final.h
	mpic++ $(FLAGS_O2) -o mpi_hybrid src/mpi_hybrid.cpp

# Task 5: OpenCL experimental path (GPU assignment + CPU reduction)
# OpenCL GPU experimental target
opencl_gpu: src/opencl/main_opencl.cpp src/opencl/kmeans_assign.cl
	$(CXX) -O3 -fopenmp $(OPENCL_CFLAGS) -o opencl_gpu src/opencl/main_opencl.cpp $(OPENCL_LIBS)

# ─── Run experiments ─────────────────────────────────────────────────────────
run:
	for T in 1 2 4 8; do \
		echo "--- $$T threads ---"; \
		OMP_NUM_THREADS=$$T ./baseline; \
		OMP_NUM_THREADS=$$T ./omp_thread_local; \
		OMP_NUM_THREADS=$$T ./soa_layout; \
		OMP_NUM_THREADS=$$T ./simd_argmin; \
		OMP_NUM_THREADS=$$T ./optimized_final; \
	done

# Run MPI version (1,2,4,8 ranks)
run_mpi:
	for R in 1 2 4 8; do \
		echo "--- $$R MPI ranks ---"; \
		mpirun -np $$R ./mpi_hybrid; \
	done

# Run only the final version across thread counts (quick benchmark)
run_final:
	for T in 1 2 4 8; do \
		echo "--- $$T threads ---"; \
		OMP_NUM_THREADS=$$T ./sequential; \
		OMP_NUM_THREADS=$$T ./optimized_final; \
	done

# Run OpenCL experiment with configurable problem size
run_task5_opencl: opencl_gpu
	./opencl_gpu $(NPOINTS) $(NCLUSTERS) $(MAX_ITERS)

# ─── Clean ───────────────────────────────────────────────────────────────────
clean:
	rm -f sequential baseline omp_thread_local soa_layout simd_argmin optimized_final mpi_hybrid opencl_gpu