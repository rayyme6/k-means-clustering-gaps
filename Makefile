# ─── Compiler ────────────────────────────────────────────────────────────────
CXX = g++

# Base flags used by all targets
BASE_FLAGS = -fopenmp -mavx2

# CHANGE: separate flag sets per task
# task1/task2/task3 keep -O2 so benchmark comparisons are fair
# final gets -O3 -march=native -mfma for the full optimisation stack
FLAGS_O2   = -O2 $(BASE_FLAGS)
FLAGS_O3   = -O3 -march=native -mfma $(BASE_FLAGS)

# ─── Targets ─────────────────────────────────────────────────────────────────
# CHANGE: added task3_fixed, task5, final to the all target
all: sequential baseline task1 task2 task3 task3_fixed task5 final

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

# ─── Run experiments ─────────────────────────────────────────────────────────
# CHANGE: added task3_fixed, task5, final to the run loop
run:
	for T in 1 2 4 8; do \
		echo "--- $$T threads ---"; \
		OMP_NUM_THREADS=$$T ./baseline; \
		OMP_NUM_THREADS=$$T ./task1; \
		OMP_NUM_THREADS=$$T ./task2; \
		OMP_NUM_THREADS=$$T ./task3_fixed; \
		OMP_NUM_THREADS=$$T ./task5; \
		OMP_NUM_THREADS=$$T ./final; \
	done

# Run only the final version across thread counts (quick benchmark)
run_final:
	for T in 1 2 4 8; do \
		echo "--- $$T threads ---"; \
		OMP_NUM_THREADS=$$T ./sequential; \
		OMP_NUM_THREADS=$$T ./final; \
	done

# ─── Clean ───────────────────────────────────────────────────────────────────
# CHANGE: added task3_fixed, task5, final to clean
clean:
	rm -f sequential baseline task1 task2 task3 task3_fixed task5 final