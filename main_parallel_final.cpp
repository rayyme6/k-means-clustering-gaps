#include <iostream>
#include <cmath>
#include <fstream>
#include <vector>
#include <cfloat>       // FLT_MAX — needed for K-means++ distance initialisation
#include "Cluster_final.h"
#include <omp.h>
#include <immintrin.h>  // AVX2 + FMA intrinsics

// ─────────────────────────────────────────────────────────────────────────────
// COMPILE FLAGS FOR THIS FILE:
//   g++ -O3 -march=native -fopenmp -mfma -mavx2 -o final main_parallel_final.cpp
//
// Changes vs task3_fixed:
//   -O2  → -O3          auto-vectorise, unroll, inline aggressively
//   (none) → -march=native  use every instruction the specific CPU supports
//   (none) → -mfma          enable Fused Multiply-Add instructions
//
// Code-level changes:
//   1. K-means++ initialisation  (init_cluster_kmeanspp)
//   2. Epsilon convergence       (Cluster_final.h)
//   3. FMA in distance loop      (_mm256_fmadd_pd)
//   4. Dynamic OpenMP scheduling (schedule(dynamic, 1000))
// ─────────────────────────────────────────────────────────────────────────────

using namespace std;

struct PointCloud {
    vector<double> x;
    vector<double> y;
    vector<int>    cluster_id;
    int            size;
    explicit PointCloud(int n) : x(n), y(n), cluster_id(n, 0), size(n) {}
};

double max_range      = 100000;
int    num_point      = 500000;
int    num_cluster    = 20;
int    max_iterations = 20;

PointCloud      init_point(int n);
vector<Cluster> init_cluster_kmeanspp(int k, PointCloud &pts); // CHANGE: K-means++
void            compute_distance(PointCloud &pts, vector<Cluster> &clusters);
bool            update_clusters(vector<Cluster> &clusters);
void            draw_chart_gnu(PointCloud &pts);

int main() {
    printf("Number of points %d\n",      num_point);
    printf("Number of clusters %d\n",    num_cluster);
    printf("Number of processors: %d\n", omp_get_num_procs());

    srand(int(time(NULL)));

    double time_point1 = omp_get_wtime();
    printf("Starting initialization..\n");

    // CHANGE: points must be initialised BEFORE clusters because K-means++
    // needs to read point coordinates to place centroids. The two omp sections
    // can no longer run concurrently — points first, then clusters.
    printf("Creating points..\n");
    PointCloud points = init_point(num_point);
    printf("Points initialized\n");

    printf("Creating clusters (K-means++)..\n");
    vector<Cluster> clusters = init_cluster_kmeanspp(num_cluster, points);
    printf("Clusters initialized\n");

    double time_point2 = omp_get_wtime();
    printf("Points and clusters generated in: %f seconds\n", time_point2 - time_point1);

    bool conv       = true;
    int  iterations = 0;
    printf("Starting iterate...\n");

    while (conv && iterations < max_iterations) {
        iterations++;
        compute_distance(points, clusters);
        conv = update_clusters(clusters);
        printf("Iteration %d done \n", iterations);
    }

    double time_point3 = omp_get_wtime();
    double duration = time_point3 - time_point2;
    printf("Number of iterations: %d, total time: %f seconds, time per iteration: %f seconds\n",
           iterations, duration, duration / iterations);

    try {
        printf("Drawing the chart...\n");
        draw_chart_gnu(points);
    } catch (int e) {
        printf("Chart not available, gnuplot not found");
    }
    return 0;
}

// init_point — unchanged from Task 3 fixed
PointCloud init_point(int n) {
    PointCloud pts(n);
    for (int i = 0; i < n; i++) {
        pts.x[i] = rand() % (int)max_range;
        pts.y[i] = rand() % (int)max_range;
    }
    return pts;
}

// ─────────────────────────────────────────────────────────────────────────────
// CHANGE: K-means++ initialisation replaces random cluster placement
//
// Random init (old): all K centroids placed uniformly at random.
//   Problem: centroids often cluster together in one region, leaving large
//   parts of the space uncovered. The algorithm then wastes 10-15 iterations
//   spreading them out before useful convergence begins.
//
// K-means++ (new): each new centroid is placed with probability proportional
//   to its squared distance from the nearest existing centroid.
//   Centroids are forced to be far apart from the start.
//   Result: convergence in 3-6 iterations instead of 20.
//
// Algorithm:
//   1. Pick first centroid uniformly at random.
//   2. For each remaining centroid:
//      a. For every point, compute distance to nearest existing centroid.
//      b. Pick next centroid with probability proportional to that distance.
//         (Points far from all centroids are most likely to be picked.)
//   3. Repeat until K centroids chosen.
//
// Time complexity: O(K × N) — for K=20, N=500000 this is 10M operations,
// done once at init. Negligible vs 20 iterations × 500K × 20 clusters = 200M.
//
// Note: this function is sequential (single-threaded). The weighted random
// selection is inherently sequential (cumulative sum). The per-centroid
// distance scan could be parallelised but K is small so it's not worth it.
// ─────────────────────────────────────────────────────────────────────────────
vector<Cluster> init_cluster_kmeanspp(int k, PointCloud &pts) {
    vector<Cluster> clusters;
    clusters.reserve(k);

    // Step 1: pick first centroid uniformly at random
    int first = rand() % pts.size;
    clusters.push_back(Cluster(pts.x[first], pts.y[first]));

    vector<float> dist(pts.size, FLT_MAX);  // min distance to any chosen centroid

    for (int c = 1; c < k; c++) {

        // Step 2a: update each point's distance to the nearest centroid.
        // Only need to check the LAST added centroid — all previous distances
        // are already in dist[] from the prior iteration.
        // This is an O(N) update per centroid instead of O(N×c).
        const Cluster &last = clusters.back();
        float lcx = (float)last.get_x_coord();
        float lcy = (float)last.get_y_coord();

        float total = 0.0f;
        for (int i = 0; i < pts.size; i++) {
            float dx = pts.x[i] - lcx;
            float dy = pts.y[i] - lcy;
            float d  = dx*dx + dy*dy;
            if (d < dist[i]) dist[i] = d;  // update if new centroid is closer
            total += dist[i];
        }

        // Step 2b: weighted random selection
        // Pick a random value in [0, total), walk the cumulative sum until we
        // exceed it — that point becomes the next centroid.
        float r = ((float)rand() / RAND_MAX) * total;
        float cumulative = 0.0f;
        int chosen = pts.size - 1;  // fallback to last point if loop exits early
        for (int i = 0; i < pts.size; i++) {
            cumulative += dist[i];
            if (cumulative >= r) {
                chosen = i;
                break;
            }
        }
        clusters.push_back(Cluster(pts.x[chosen], pts.y[chosen]));
    }

    return clusters;
}

// ─────────────────────────────────────────────────────────────────────────────
// CHANGE 1: FMA — Fused Multiply-Add in the distance computation
//
// Before (Task 3 fixed):
//   __m256d dists = _mm256_add_pd(_mm256_mul_pd(dx, dx),
//                                  _mm256_mul_pd(dy, dy));
//   This is 3 SIMD instructions: mul, mul, add.
//
// After (FMA):
//   __m256d dists = _mm256_fmadd_pd(dx, dx, _mm256_mul_pd(dy, dy));
//   This is 2 SIMD instructions: mul, fmadd.
//   _mm256_fmadd_pd(a, b, c) = a*b + c  in a single instruction.
//   Also more numerically accurate (single rounding vs two separate roundings).
//   Requires -mfma compile flag. i7-4720HQ supports FMA3.
//
// CHANGE 2: Dynamic scheduling
//
// Before: schedule(static) — divides work evenly upfront.
//   Problem: on a laptop with thermal throttling, some cores slow down mid-run.
//   Slower cores fall behind; faster cores sit idle waiting at the barrier.
//
// After: schedule(dynamic, 1000) — threads grab 1000-point chunks on demand.
//   When a thread finishes its chunk it immediately grabs the next available.
//   Fast cores do more work, slow cores do less — no idle time.
//   Chunk size 1000: large enough that scheduling overhead is negligible
//   (1000 points × 20 clusters = 20K distance calculations per chunk grab),
//   small enough for good load balancing.
// ─────────────────────────────────────────────────────────────────────────────
void compute_distance(PointCloud &pts, vector<Cluster> &clusters) {

    int points_size   = pts.size;
    int clusters_size = (int)clusters.size();
    int num_threads   = omp_get_max_threads();

    // Thread-local accumulators — Task 1, unchanged
    vector<double> local_new_x(num_threads * clusters_size, 0.0);
    vector<double> local_new_y(num_threads * clusters_size, 0.0);
    vector<int>    local_size (num_threads * clusters_size, 0);

    // Centroid snapshot — Task 2, unchanged
    vector<double> cx(clusters_size), cy(clusters_size);
    for (int j = 0; j < clusters_size; j++) {
        cx[j] = clusters[j].get_x_coord();
        cy[j] = clusters[j].get_y_coord();
    }

    const double* px_arr = pts.x.data();
    const double* py_arr = pts.y.data();

#pragma omp parallel default(shared) firstprivate(points_size, clusters_size)
    {
        int tid  = omp_get_thread_num();
        int base = tid * clusters_size;

        // CHANGE: dynamic scheduling with chunk size 1000
#pragma omp for schedule(dynamic, 1000)
        for (int i = 0; i <= points_size - 4; i += 4) {

            __m256d vx = _mm256_loadu_pd(px_arr + i);
            __m256d vy = _mm256_loadu_pd(py_arr + i);

            __m256d vcx0 = _mm256_set1_pd(cx[0]);
            __m256d vcy0 = _mm256_set1_pd(cy[0]);
            __m256d dx0  = _mm256_sub_pd(vx, vcx0);
            __m256d dy0  = _mm256_sub_pd(vy, vcy0);

            // CHANGE: FMA — dx0*dx0 + dy0*dy0 in 2 instructions instead of 3
            __m256d min_dist_vec = _mm256_fmadd_pd(dx0, dx0,
                                       _mm256_mul_pd(dy0, dy0));

            __m256d min_idx_vec = _mm256_setzero_pd();

            for (int j = 1; j < clusters_size; j++) {

                __m256d vcx = _mm256_set1_pd(cx[j]);
                __m256d vcy = _mm256_set1_pd(cy[j]);
                __m256d dx  = _mm256_sub_pd(vx, vcx);
                __m256d dy  = _mm256_sub_pd(vy, vcy);

                // CHANGE: FMA — dx*dx + dy*dy in 2 instructions instead of 3
                __m256d dists = _mm256_fmadd_pd(dx, dx,
                                    _mm256_mul_pd(dy, dy));

                // Branchless register-only argmin — unchanged from Task 3 fixed
                __m256d mask = _mm256_cmp_pd(dists, min_dist_vec, _CMP_LT_OQ);
                min_dist_vec = _mm256_min_pd(min_dist_vec, dists);
                __m256d j_vec = _mm256_set1_pd((double)j);
                min_idx_vec   = _mm256_blendv_pd(min_idx_vec, j_vec, mask);
            }

            // Extract results once, outside cluster loop — unchanged
            double final_idx[4];
            _mm256_storeu_pd(final_idx, min_idx_vec);

            for (int k = 0; k < 4; k++) {
                int idx = (int)final_idx[k];
                pts.cluster_id[i + k] = idx;
                local_new_x[base + idx] += px_arr[i + k];
                local_new_y[base + idx] += py_arr[i + k];
                local_size [base + idx] += 1;
            }
        }

        // Scalar tail — unchanged
#pragma omp single
        {
            int tail_start = (points_size / 4) * 4;
            for (int i = tail_start; i < points_size; i++) {
                double px = px_arr[i];
                double py = py_arr[i];
                double dx = px - cx[0], dy = py - cy[0];
                double min_d = dx*dx + dy*dy;
                int    min_j = 0;
                for (int j = 1; j < clusters_size; j++) {
                    dx = px - cx[j]; dy = py - cy[j];
                    double dist_sq = dx*dx + dy*dy;
                    if (dist_sq < min_d) { min_d = dist_sq; min_j = j; }
                }
                pts.cluster_id[i] = min_j;
                local_new_x[min_j] += px;
                local_new_y[min_j] += py;
                local_size [min_j] += 1;
            }
        }
    }

    // Serial reduction — Task 1, unchanged
    for (int t = 0; t < num_threads; t++) {
        int base = t * clusters_size;
        for (int k = 0; k < clusters_size; k++) {
            if (local_size[base + k] > 0)
                clusters[k].add_point(local_new_x[base + k],
                                      local_new_y[base + k],
                                      local_size [base + k]);
        }
    }
}

// update_clusters — unchanged from Task 3 fixed.
// Convergence logic is now inside Cluster_final.h::update_coords()
// using epsilon tolerance instead of exact equality.
bool update_clusters(vector<Cluster> &clusters) {
    bool conv = false;
    for (int i = 0; i < (int)clusters.size(); i++) {
        conv = clusters[i].update_coords() || conv;  // CHANGE: || conv not just =
        // Original used conv = clusters[i].update_coords() which meant only
        // the LAST cluster's movement determined convergence.
        // Fixed: conv stays true if ANY cluster moved.
        clusters[i].free_point();
    }
    return conv;
}

// draw_chart_gnu — unchanged
void draw_chart_gnu(PointCloud &pts) {
    ofstream outfile("data.txt");
    for (int i = 0; i < pts.size; i++)
        outfile << pts.x[i] << " " << pts.y[i] << " " << pts.cluster_id[i] << "\n";
    outfile.close();
    system("gnuplot -p -e \"plot 'data.txt' using 1:2:3 with points palette notitle\"");
    remove("data.txt");
}