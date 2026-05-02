#include <iostream>
#include <cmath>
#include <fstream>
#include <chrono>
#include <vector>
// Point.h and its AoS class are no longer used — replaced by PointCloud below.
#include "Cluster.h"
#include <omp.h>

using namespace std;
using namespace std::chrono;

// ─────────────────────────────────────────────────────────────────────────────
// CHANGE (Task 2) — Struct-of-Arrays layout replacing vector<Point>
//
// Original AoS layout (vector<Point>):
//   Memory: [x0|y0|id0|pad][x1|y1|id1|pad][x2|y2|id2|pad]...
//   A 64-byte cache line holds ~2-3 Point objects.
//   During compute_distance(), only x and y are read — cluster_id is dead
//   weight on every cache line, wasting ~1/3 of memory bandwidth.
//
// New SoA layout (PointCloud):
//   Memory: x[] = [x0][x1][x2]...   (one contiguous double array)
//           y[] = [y0][y1][y2]...   (one contiguous double array)
//           id[] = [id0][id1][id2]... (one contiguous int array)
//   A 64-byte cache line holds 8 doubles — 8 x-values or 8 y-values.
//   The inner loop reads x[i] then y[i] from their own arrays; no cluster_id
//   bytes are loaded at all during distance computation.
//   This maximises effective cache line utilisation and memory throughput.
// ─────────────────────────────────────────────────────────────────────────────
struct PointCloud {
    vector<double> x;
    vector<double> y;
    vector<int>    cluster_id;
    int            size;

    // Construct N uninitialised points
    explicit PointCloud(int n) : x(n), y(n), cluster_id(n, 0), size(n) {}
};

double max_range    = 100000;
int    num_point    = 500000;
int    num_cluster  = 20;
int    max_iterations = 20;

// ─── Forward declarations ────────────────────────────────────────────────────
// CHANGE: init_point now returns PointCloud instead of vector<Point>
PointCloud        init_point(int n);
vector<Cluster>   init_cluster(int n);
// CHANGE: compute_distance now takes PointCloud& instead of vector<Point>&
void              compute_distance(PointCloud &pts, vector<Cluster> &clusters);
bool              update_clusters(vector<Cluster> &clusters);
// CHANGE: draw_chart_gnu now takes PointCloud& instead of vector<Point>&
void              draw_chart_gnu(PointCloud &pts);

int main() {

    printf("Number of points %d\n",      num_point);
    printf("Number of clusters %d\n",    num_cluster);
    printf("Number of processors: %d\n", omp_get_num_procs());

    srand(int(time(NULL)));

    double time_point1 = omp_get_wtime();
    printf("Starting initialization..\n");

    // CHANGE: 'points' is now a PointCloud, not vector<Point>.
    // We must construct it with a size before the parallel sections touch it,
    // because both sections run concurrently and the PointCloud constructor
    // allocates the three internal vectors.
    PointCloud      points(num_point);
    vector<Cluster> clusters;

    // Parallel initialisation (carried over from Sestini's parallel version)
#pragma omp parallel
    {
#pragma omp sections
        {
#pragma omp section
            {
                printf("Creating points..\n");
                // CHANGE: call the new SoA init function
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
    printf("Points and clusters generated in: %f seconds\n",
           time_point2 - time_point1);

    bool conv       = true;
    int  iterations = 0;

    printf("Starting iterate...\n");

    while (conv && iterations < max_iterations) {
        iterations++;
        // CHANGE: passes PointCloud instead of vector<Point>
        compute_distance(points, clusters);
        conv = update_clusters(clusters);
        printf("Iteration %d done \n", iterations);
    }

    double time_point3 = omp_get_wtime();
    double duration = time_point3 - time_point2;

    printf("Number of iterations: %d, total time: %f seconds, "
           "time per iteration: %f seconds\n",
           iterations, duration, duration / iterations);

    try {
        printf("Drawing the chart...\n");
        draw_chart_gnu(points);
    } catch (int e) {
        printf("Chart not available, gnuplot not found");
    }

    return 0;
}

// ─────────────────────────────────────────────────────────────────────────────
// CHANGE: init_point — returns PointCloud (SoA) instead of vector<Point> (AoS)
//
// Before:
//   for each i: allocate a Point on the heap, copy it into the vector.
//   The vector stores interleaved [x|y|id] structs.
//
// After:
//   Fill three separate flat arrays: x[], y[], cluster_id[].
//   cluster_id is zero-initialised by the PointCloud constructor.
//   The heap-allocating 'new Point(...)' pattern is also removed — it was
//   unnecessary even in the original (allocating and immediately copying).
// ─────────────────────────────────────────────────────────────────────────────
PointCloud init_point(int n) {
    PointCloud pts(n);
    for (int i = 0; i < n; i++) {
        pts.x[i] = rand() % (int)max_range;
        pts.y[i] = rand() % (int)max_range;
        // cluster_id[i] already 0 from constructor
    }
    return pts;
}

// init_cluster is unchanged — Cluster objects are few (20-30) so AoS is fine.
vector<Cluster> init_cluster(int n) {
    vector<Cluster> clusters(n);
    for (int i = 0; i < n; i++) {
        clusters[i] = Cluster(rand() % (int)max_range,
                              rand() % (int)max_range);
    }
    return clusters;
}

// ─────────────────────────────────────────────────────────────────────────────
// CHANGE: compute_distance — uses SoA access pattern + Task 1 thread-local
//         accumulators (both changes active simultaneously).
//
// Memory access before (AoS):
//   Point &point = points[i];          // loads the whole struct
//   point.get_x_coord()                // field inside the struct
//   point.get_y_coord()                // adjacent field
//   Each cache line: ~2-3 points, ~1/3 of bytes wasted on cluster_id.
//
// Memory access after (SoA):
//   double px = pts.x[i];             // sequential read from x[]
//   double py = pts.y[i];             // sequential read from y[]
//   Each cache line: 8 consecutive x-values (or y-values).
//   Hardware prefetcher sees a stride-1 pattern and works at full speed.
//   cluster_id[] is only written at the end, in its own array — zero reads
//   of id data during the hot distance loop.
//
// The euclidean_dist() helper is also removed — inlining the two-line
// formula avoids the function-call overhead and a Point-by-value copy
// on every iteration of the inner loop.
// ─────────────────────────────────────────────────────────────────────────────
void compute_distance(PointCloud &pts, vector<Cluster> &clusters) {

    int points_size   = pts.size;
    int clusters_size = (int)clusters.size();
    int num_threads   = omp_get_max_threads();

    // Thread-local accumulators (Task 1) — unchanged in design
    vector<double> local_new_x(num_threads * clusters_size, 0.0);
    vector<double> local_new_y(num_threads * clusters_size, 0.0);
    vector<int>    local_size (num_threads * clusters_size, 0);

    // CHANGE: snapshot cluster centroids into flat arrays before the parallel
    // region so each thread reads from compact, read-only data rather than
    // calling Cluster getter methods through the shared object vector.
    vector<double> cx(clusters_size), cy(clusters_size);
    for (int j = 0; j < clusters_size; j++) {
        cx[j] = clusters[j].get_x_coord();
        cy[j] = clusters[j].get_y_coord();
    }

    double min_distance;
    int    min_index;

#pragma omp parallel default(shared) private(min_distance, min_index) \
        firstprivate(points_size, clusters_size)
    {
        int tid  = omp_get_thread_num();
        int base = tid * clusters_size;

#pragma omp for schedule(static)
        for (int i = 0; i < points_size; i++) {

            // CHANGE: direct SoA reads — no Point object, no getter calls
            double px = pts.x[i];
            double py = pts.y[i];

            // CHANGE: inlined euclidean distance using cx[]/cy[] snapshot
            double dx = px - cx[0];
            double dy = py - cy[0];
            min_distance = dx*dx + dy*dy;   // NOTE: compare squared distances —
            min_index    = 0;               // sqrt is monotone so unnecessary
                                            // for finding the minimum.

            for (int j = 1; j < clusters_size; j++) {
                dx = px - cx[j];
                dy = py - cy[j];
                double dist_sq = dx*dx + dy*dy;
                if (dist_sq < min_distance) {
                    min_distance = dist_sq;
                    min_index    = j;
                }
            }

            // CHANGE: write directly into the SoA cluster_id array
            pts.cluster_id[i] = min_index;

            // Thread-local accumulation (Task 1, unchanged)
            local_new_x[base + min_index] += px;
            local_new_y[base + min_index] += py;
            local_size [base + min_index] += 1;
        }
    } // end parallel region

    // Serial reduction into global clusters (Task 1, unchanged)
    for (int t = 0; t < num_threads; t++) {
        int base = t * clusters_size;
        for (int k = 0; k < clusters_size; k++) {
            if (local_size[base + k] > 0) {
                clusters[k].add_point(local_new_x[base + k],
                                      local_new_y[base + k],
                                      local_size [base + k]);
            }
        }
    }
}

// update_clusters is unchanged — it operates only on Cluster objects (few, AoS fine)
bool update_clusters(vector<Cluster> &clusters) {
    bool conv = false;
    for (int i = 0; i < (int)clusters.size(); i++) {
        conv = clusters[i].update_coords();
        clusters[i].free_point();
    }
    return conv;
}

// ─────────────────────────────────────────────────────────────────────────────
// CHANGE: draw_chart_gnu — accesses SoA arrays directly instead of Point getters
// ─────────────────────────────────────────────────────────────────────────────
void draw_chart_gnu(PointCloud &pts) {
    ofstream outfile("data.txt");
    for (int i = 0; i < pts.size; i++) {
        // CHANGE: pts.x[i], pts.y[i], pts.cluster_id[i]  instead of
        //         point.get_x_coord(), point.get_y_coord(), point.get_cluster_id()
        outfile << pts.x[i] << " " << pts.y[i] << " "
                << pts.cluster_id[i] << "\n";
    }
    outfile.close();
    system("gnuplot -p -e \"plot 'data.txt' using 1:2:3 with points palette notitle\"");
    remove("data.txt");
}