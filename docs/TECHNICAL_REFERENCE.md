# Technical Implementation Reference: Each Optimization

This document shows the actual code changes for each optimization task.

---

## 📋 Baseline: Original Parallel Implementation

**File**: `original_code/Parallel-K-Means-master/main_parallel.cpp`

**Problem**: Heavy use of atomic operations on shared centroid accumulators

```cpp
// Baseline approach (BAD for parallelization)
#pragma omp parallel for
for (int i = 0; i < num_points; i++) {
    Point& p = points[i];
    
    // Find nearest cluster
    int closest_cluster = find_closest_cluster(p, clusters);
    
    // Atomic operation on SHARED cluster centroid
    #pragma omp atomic
    clusters[closest_cluster].x_sum += p.x;  // CONTENTION!
    
    #pragma omp atomic
    clusters[closest_cluster].y_sum += p.y;  // CONTENTION!
    
    #pragma omp atomic
    clusters[closest_cluster].point_count++;  // CONTENTION!
}
```

**Why it's slow**:
- Every write to `clusters[id].x_sum` requires exclusive access
- At 8 threads with 500K points: ~62K points per thread
- All threads compete for same cache line → false sharing
- **Result**: 0.418x speedup at 8 threads (DEGRADES!)

---

## ✅ Task 1: Thread-Local Accumulators

**File**: `main_parallel.cpp`

**Key Change**: Eliminate atomics by using thread-local buffers

```cpp
// Task 1: Thread-local accumulators (GOOD)
#pragma omp parallel
{
    // Each thread gets private accumulator buffers
    vector<double> local_x_sum(num_clusters, 0.0);
    vector<double> local_y_sum(num_clusters, 0.0);
    vector<int> local_count(num_clusters, 0);
    
    #pragma omp for
    for (int i = 0; i < num_points; i++) {
        Point& p = points[i];
        
        // Find nearest cluster
        int closest_cluster = find_closest_cluster(p, clusters);
        
        // LOCAL write (no atomic needed!)
        local_x_sum[closest_cluster] += p.x;    // Fast!
        local_y_sum[closest_cluster] += p.y;    // Fast!
        local_count[closest_cluster]++;          // Fast!
    }
    
    // Combine phase: minimal contention
    #pragma omp critical
    {
        for (int j = 0; j < num_clusters; j++) {
            clusters[j].x_sum += local_x_sum[j];
            clusters[j].y_sum += local_y_sum[j];
            clusters[j].point_count += local_count[j];
        }
    }
}
```

**Why it's fast**:
- ✅ No atomic operations in hot loop
- ✅ Each thread writes to private memory (no contention)
- ✅ Single combine phase with minimal contention
- ✅ **Result**: 2.423x speedup at 8 threads (EXCELLENT!)

**Memory Impact**: ~8 × 20 clusters × 16 bytes = 2.56 KB (negligible)

---

## ✅ Task 2: Struct-of-Arrays (SoA) + Sqrt Elimination

**File**: `main_parallel_task2.cpp`

### Change 1: Data Structure Layout

```cpp
// BEFORE: Array-of-Structs (poor cache locality)
struct Point {
    double x, y;
    int cluster_id;
};
vector<Point> points;  // Interleaved: [x1,y1,c1,x2,y2,c2,...]

// AFTER: Struct-of-Arrays (excellent cache locality)
struct PointCloud {
    vector<double> x, y;
    vector<int> cluster_id;
    int size;
};
PointCloud points;  // Contiguous: [x1,x2,x3,...], [y1,y2,y3,...], [c1,c2,...]
```

**Why SoA is better**:
- ✅ Accessing points[i].x and points[i].y touches fewer cache lines
- ✅ Can prefetch continuous x values efficiently
- ✅ Vectorization-friendly for SIMD operations

### Change 2: Sqrt Elimination

```cpp
// Before: distance = sqrt((p.x - c.x)² + (p.y - c.y)²)
// After: skip sqrt, use squared distance for comparison
// Since sqrt is monotonic, argmin(distance) = argmin(distance²)
```

**Why this matters**:
- ✅ Better cache locality (fewer L1 misses)
- ✅ Reduced arithmetic: Sqrt is expensive (~20-40 cycles)
- ✅ For 500K points × 20 clusters = 10M sqrt operations eliminated
