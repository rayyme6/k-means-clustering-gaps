# ─── Compiler ────────────────────────────────────────────────────────────────
CXX = g++

# Base flags used by all targets
BASE_FLAGS = -fopenmp -mavx2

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
all: sequential baseline task1 task2 task3 final mpi

# Sequential baseline (Sestini original)
sequential: original_code/Parallel-K-Means-master/main_sequential.cpp
	$(CXX) $(FLAGS_O2) -o sequential original_code/Parallel-K-Means-master/main_sequential.cpp

# Parallel baseline (Sestini original — atomic version)
baseline: original_code/Parallel-K-Means-master/main_parallel.cpp
	$(CXX) $(FLAGS_O2) -o baseline original_code/Parallel-K-Means-master/main_parallel.cpp

# Task 1: thread-local accumulators (eliminates atomic contention)
task1: main_parallel.cpp
	$(CXX) $(FLAGS_O2) -o task1 main_parallel.cpp

# Task 2: Struct-of-Arrays layout + sqrt elimination
task2: main_parallel_task2.cpp
	$(CXX) $(FLAGS_O2) -o task2 main_parallel_task2.cpp

# Task 3 original (store-to-load stall version — kept for comparison)
task3: main_parallel_task3.cpp
	$(CXX) $(FLAGS_O2) -o task3 main_parallel_task3.cpp

# CHANGE: Final — K-means++, epsilon convergence, FMA, -O3, dynamic scheduling
# Uses FLAGS_O3 because -mfma and -march=native are required for this target
final: main_parallel_final.cpp Cluster_final.h
	$(CXX) $(FLAGS_O3) -o final main_parallel_final.cpp

# MPI Hybrid target
# Keep the MPI build aligned with the baseline optimization level for fair comparison.
mpi: main_parallel_mpi.cpp Cluster_final.h
	mpic++ $(FLAGS_O2) -o mpi main_parallel_mpi.cpp

# Task 5: OpenCL experimental path (GPU assignment + CPU reduction)
task5_opencl: task5/main_opencl.cpp task5/kmeans_assign.cl
	$(CXX) -O3 -fopenmp $(OPENCL_CFLAGS) -o task5_opencl task5/main_opencl.cpp $(OPENCL_LIBS)

# ─── Run experiments ─────────────────────────────────────────────────────────
run:
	for T in 1 2 4 8; do \
		echo "--- $$T threads ---"; \
		OMP_NUM_THREADS=$$T ./baseline; \
		OMP_NUM_THREADS=$$T ./task1; \
		OMP_NUM_THREADS=$$T ./task2; \
		OMP_NUM_THREADS=$$T ./task3; \
		OMP_NUM_THREADS=$$T ./final; \
	done

# Run MPI version (1,2,4,8 ranks)
run_mpi:
	for R in 1 2 4 8; do \
		echo "--- $$R MPI ranks ---"; \
		mpirun -np $$R ./mpi; \
	done

# Run only the final version across thread counts (quick benchmark)
run_final:
	for T in 1 2 4 8; do \
		echo "--- $$T threads ---"; \
		OMP_NUM_THREADS=$$T ./sequential; \
		OMP_NUM_THREADS=$$T ./final; \
			done

# Run OpenCL experiment with configurable problem size
run_task5_opencl: task5_opencl
	./task5_opencl $(NPOINTS) $(NCLUSTERS) $(MAX_ITERS)

# ─── Clean ───────────────────────────────────────────────────────────────────
clean:
	rm -f sequential baseline task1 task2 task3 final mpi task5_opencl

verify:
	@echo "Verifying MPI vs baseline with fixed seed..."
	@if command -v mpirun >/dev/null 2>&1; then \
		OMP_NUM_THREADS=1 VERIF=1 VERIF_SEED=123 mpirun -np 1 ./mpi; \
	else \
		echo "mpirun not found, skipping MPI run"; \
	fi
	OMP_NUM_THREADS=1 VERIF=1 VERIF_SEED=123 ./baseline
	python3 tools/verify_kmeans_results.py
