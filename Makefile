# Compiler

CXX = g++
CXXFLAGS = -O2 -fopenmp

# Targets

all: baseline task1 sequential

# Your parallel version

task1: main_parallel.cpp
	$(CXX) $(CXXFLAGS) -o task1 main_parallel.cpp

# Original parallel (baseline)

baseline: original_code/Parallel-K-Means-master/main_parallel.cpp
	$(CXX) $(CXXFLAGS) -o baseline original_code/Parallel-K-Means-master/main_parallel.cpp

# Sequential version

sequential: original_code/Parallel-K-Means-master/main_sequential.cpp
	$(CXX) $(CXXFLAGS) -o sequential original_code/Parallel-K-Means-master/main_sequential.cpp

# Run all experiments

run:
	for T in 1 2 4 8; do 
	echo "--- $$T threads ---"; 
	OMP_NUM_THREADS=$$T ./baseline; 
	OMP_NUM_THREADS=$$T ./task1; 
	done

# Clean binaries

clean:
	rm -f baseline task1 sequential
