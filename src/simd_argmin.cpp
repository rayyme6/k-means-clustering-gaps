#include <iostream>
#include <cmath>
#include <fstream>
#include <vector>
#include "Cluster.h"
#include <omp.h>
#include <immintrin.h>

using namespace std;

struct PointCloud {
    vector<double> x;
    vector<double> y;
    vector<int>    cluster_id;
    int            size;
    explicit PointCloud(int n) : x(n), y(n), cluster_id(n, 0), size(n) {}
};

double max_range     = 100000;
int    num_point     = 500000;
int    num_cluster   = 20;
int    max_iterations = 20;

PointCloud      init_point(int n);
vector<Cluster> init_cluster(int n);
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

    PointCloud      points(num_point);
    vector<Cluster> clusters;

#pragma omp parallel
    {
#pragma omp sections
        {
#pragma omp section
            {
                printf("Creating points..\n");
                points = init_point(num_point);
                printf("Points initialized \n");
            }
#pragma omp section
            {
                printf("Creating clusters..\n");
                clusters = init_cluster(num_cluster);
                printf("Clusters initialized \n");
            }
        }
    }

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

PointCloud init_point(int n) {
    PointCloud pts(n);
    for (int i = 0; i < n; i++) {
        pts.x[i] = rand() % (int)max_range;
        pts.y[i] = rand() % (int)max_range;
    }
    return pts;
}

vector<Cluster> init_cluster(int n) {
    vector<Cluster> clusters(n);
    for (int i = 0; i < n; i++)
        clusters[i] = Cluster(rand() % (int)max_range, rand() % (int)max_range);
    return clusters;
}

// ─────────────────────────────────────────────────────────────────────────────
// FIX: what was wrong in the original Task 3
//
// The original inner loop did this every iteration over j clusters:
//
//   double d[4];
//   _mm256_storeu_pd(d, dists);          // ← write 4 doubles to stack memory
//   if (d[0] < min_dist[0]) { ... }      // ← read them back immediately
//   if (d[1] < min_dist[1]) { ... }
//   ...
//
// The store followed immediately by a load is a "store-to-load forwarding"
// stall — the CPU must wait for the store to complete before the load can
// read it, costing ~5–10 cycles per cluster per group of 4 points.
// With 20 clusters × 125,000 groups = 2.5M stalls per iteration.
// This is why Task 3 was slower than Task 2.
//
// THE FIX: keep everything in SIMD registers throughout the cluster loop.
// Never store to memory inside the hot loop. Only extract to scalar ONCE,
// after the cluster loop finishes, to write the final result.
//
// How SIMD argmin works without a scalar fallback:
//
//   min_dist_vec : __m256d  — holds current minimum distance for each of
//                             the 4 points, updated each iteration via
//                             _mm256_min_pd (purely in registers, no memory).
//
//   min_idx_vec  : __m256d  — holds the cluster index (as a double) for
//                             the current minimum of each of the 4 points.
//                             Updated using _mm256_blendv_pd:
//                               blendv selects from two sources lane-by-lane
//                               based on a mask. The mask is produced by
//                               _mm256_cmp_pd(new_dist, min_dist, _CMP_LT_OQ)
//                               which gives all-1-bits in lanes where new_dist
//                               is less than min_dist, all-0-bits otherwise.
//                             So: min_idx_vec = blendv(min_idx_vec,
//                                                      j_vec, mask)
//                             means: for each lane, if new distance was
//                             smaller, take j; otherwise keep old index.
//
//   This is a fully branchless, register-only update — zero memory traffic
//   in the hot loop. The store to extract final results happens once per
//   group of 4 points, outside the cluster loop.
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

#pragma omp for schedule(static)
        for (int i = 0; i <= points_size - 4; i += 4) {

            // Load 4 points — unchanged from original Task 3
            __m256d vx = _mm256_loadu_pd(px_arr + i);
            __m256d vy = _mm256_loadu_pd(py_arr + i);

            // ── FIX: initialise min tracking entirely in SIMD registers ───────
            // Compute distance to cluster 0 for all 4 points
            __m256d vcx0 = _mm256_set1_pd(cx[0]);
            __m256d vcy0 = _mm256_set1_pd(cy[0]);
            __m256d dx0  = _mm256_sub_pd(vx, vcx0);
            __m256d dy0  = _mm256_sub_pd(vy, vcy0);

            // min_dist_vec: current per-lane minimum squared distance
            // Stays in a register — never written to memory during the loop
            __m256d min_dist_vec = _mm256_add_pd(_mm256_mul_pd(dx0, dx0),
                                                  _mm256_mul_pd(dy0, dy0));

            // min_idx_vec: current per-lane winning cluster index, stored as
            // double so it lives in the same FP register file as min_dist_vec.
            // We convert back to int only once, after the loop.
            __m256d min_idx_vec = _mm256_setzero_pd();  // all lanes = 0.0 (cluster 0)

            // ── FIX: cluster loop — fully register-resident, no memory stores ─
            for (int j = 1; j < clusters_size; j++) {

                // Broadcast centroid j
                __m256d vcx = _mm256_set1_pd(cx[j]);
                __m256d vcy = _mm256_set1_pd(cy[j]);

                // Squared distance for all 4 points vs cluster j
                __m256d dx    = _mm256_sub_pd(vx, vcx);
                __m256d dy    = _mm256_sub_pd(vy, vcy);
                __m256d dists = _mm256_add_pd(_mm256_mul_pd(dx, dx),
                                               _mm256_mul_pd(dy, dy));

                // ── FIX: branchless register-only argmin update ───────────────
                //
                // mask: all-1-bits in lane k if dists[k] < min_dist_vec[k]
                //        all-0-bits otherwise
                // _CMP_LT_OQ = less-than, ordered, quiet (NaN-safe)
                __m256d mask = _mm256_cmp_pd(dists, min_dist_vec, _CMP_LT_OQ);

                // Update min distance: take lane-wise minimum — still in register
                min_dist_vec = _mm256_min_pd(min_dist_vec, dists);

                // Update min index: blendv selects j where mask is all-1,
                // keeps old index where mask is all-0.
                // j_vec: broadcast current cluster index as double into all lanes
                __m256d j_vec = _mm256_set1_pd((double)j);
                min_idx_vec = _mm256_blendv_pd(min_idx_vec, j_vec, mask);
                // ← This replaces the store+4 scalar comparisons that were
                //   killing performance. Zero memory traffic. Pure registers.
            }

            // ── Extract results — happens ONCE per group of 4, outside the cluster loop ──
            // Only now do we move data from SIMD registers to scalar memory.
            double final_dist[4];   // unused but kept for clarity / debugging
            double final_idx[4];
            _mm256_storeu_pd(final_dist, min_dist_vec);
            _mm256_storeu_pd(final_idx,  min_idx_vec);

            // Write cluster assignments and accumulate — same as before
            for (int k = 0; k < 4; k++) {
                int idx = (int)final_idx[k];
                pts.cluster_id[i + k] = idx;
                local_new_x[base + idx] += px_arr[i + k];
                local_new_y[base + idx] += py_arr[i + k];
                local_size [base + idx] += 1;
            }
        }

        // Scalar tail — unchanged, handles last (N % 4) points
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

bool update_clusters(vector<Cluster> &clusters) {
    bool conv = false;
    for (int i = 0; i < (int)clusters.size(); i++) {
        conv = clusters[i].update_coords();
        clusters[i].free_point();
    }
    return conv;
}

void draw_chart_gnu(PointCloud &pts) {
    ofstream outfile("data.txt");
    for (int i = 0; i < pts.size; i++)
        outfile << pts.x[i] << " " << pts.y[i] << " " << pts.cluster_id[i] << "\n";
    outfile.close();
    system("gnuplot -p -e \"plot 'data.txt' using 1:2:3 with points palette notitle\"");
    remove("data.txt");
}
