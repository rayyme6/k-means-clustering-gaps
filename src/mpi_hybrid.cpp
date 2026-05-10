#include <iostream>
#include <cmath>
#include <fstream>
#include <vector>
#include <ctime>
#include <omp.h>
#include <immintrin.h>
#include <mpi.h>
#include <cstdlib>
#include <cstdio>
#include <string>

using namespace std;

struct PointCloud {
    vector<double> x;
    vector<double> y;
    vector<int>    cluster_id;
    int            size;
    explicit PointCloud(int n) : x(n), y(n), cluster_id(n, 0), size(n) {}
};

class Point {
public:
    Point(double x_coord, double y_coord) {
        this->x_coord = x_coord;
        this->y_coord = y_coord;
        cluster_id = 0;
    }

    Point() {
        x_coord = 0;
        y_coord = 0;
        cluster_id = 0;
    }

    double get_x_coord() { return this->x_coord; }
    double get_y_coord() { return this->y_coord; }
    int get_cluster_id() { return cluster_id; }
    void set_cluster_id(int cluster_id) { this->cluster_id = cluster_id; }

private:
    double x_coord;
    double y_coord;
    int cluster_id;
};

class Cluster {
public:
    Cluster(double x_coord, double y_coord) {
        new_x_coord = 0;
        new_y_coord = 0;
        size = 0;
        this->x_coord = x_coord;
        this->y_coord = y_coord;
    }

    Cluster() {
        new_x_coord = 0;
        new_y_coord = 0;
        size = 0;
        this->x_coord = 0;
        this->y_coord = 0;
    }

    void add_point(double sum_x, double sum_y, int count) {
#pragma omp atomic
        new_x_coord += sum_x;
#pragma omp atomic
        new_y_coord += sum_y;
#pragma omp atomic
        size += count;
    }

    void free_point() {
        this->size = 0;
        this->new_x_coord = 0;
        this->new_y_coord = 0;
    }

    double get_x_coord() const { return this->x_coord; }
    double get_y_coord() const { return this->y_coord; }
    double get_new_x_coord() const { return new_x_coord; }
    double get_new_y_coord() const { return new_y_coord; }
    int    get_accum_size()  const { return size; }

    void set_accumulators(double sum_x, double sum_y, int count) {
        new_x_coord = sum_x;
        new_y_coord = sum_y;
        size = count;
    }

    void set_x_coord(double x) { x_coord = x; }
    void set_y_coord(double y) { y_coord = y; }

    bool update_coords() {
        if (this->x_coord == new_x_coord / this->size &&
            this->y_coord == new_y_coord / this->size) {
            return false;
        }

        this->x_coord = new_x_coord / this->size;
        this->y_coord = new_y_coord / this->size;

        return true;
    }

private:
    double x_coord;
    double y_coord;
    double new_x_coord;
    double new_y_coord;
    int    size;
};

double max_range      = 100000;
int    num_point      = 500000;
int    num_cluster    = 20;
int    max_iterations = 20;

void            compute_distance(PointCloud &pts, vector<Cluster> &clusters);
bool            update_clusters(vector<Cluster> &clusters);
void            draw_chart_gnu(PointCloud &pts, int rank, int num_ranks,
                               const vector<int> &counts, const vector<int> &displs);

// init_cluster: baseline-compatible random centroid initialization
vector<Cluster> init_cluster_random(int k) {
    vector<Cluster> clusters(k);
    Cluster* ptr = &clusters[0];
    for (int i = 0; i < k; i++) {
        Cluster *cluster = new Cluster(rand() % (int)max_range, rand() % (int)max_range);
        ptr[i] = *cluster;
    }
    return clusters;
}

bool update_cluster_exact(Cluster &cluster) {
    double new_x = cluster.get_new_x_coord() / cluster.get_accum_size();
    double new_y = cluster.get_new_y_coord() / cluster.get_accum_size();

    if (cluster.get_x_coord() == new_x && cluster.get_y_coord() == new_y) {
        cluster.set_x_coord(new_x);
        cluster.set_y_coord(new_y);
        cluster.free_point();
        return false;
    }

    cluster.set_x_coord(new_x);
    cluster.set_y_coord(new_y);
    cluster.free_point();
    return true;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, num_ranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &num_ranks);

    if (rank == 0) {
        printf("MPI Hybrid K-Means: %d ranks, %d OpenMP threads/rank\n",
               num_ranks, omp_get_max_threads());
        printf("Number of points: %d\n", num_point);
        printf("Number of clusters: %d\n", num_cluster);
    }

    unsigned int seed = (unsigned int)(time(NULL)) + rank * 1000;
    const char* verif_seed = getenv("VERIF_SEED");
    if (verif_seed) seed = (unsigned int) std::stoul(verif_seed);
    srand(seed);
    double time_start = MPI_Wtime();

    // STEP 1: Rank 0 creates ALL points
    PointCloud *all_pts = nullptr;
    vector<Cluster> clusters;
    if (rank == 0) {
        printf("Starting initialization..\n");
        #pragma omp parallel
        {
            #pragma omp sections
            {
                #pragma omp section
                {
                    printf("Creating points..\n");
                    all_pts = new PointCloud(num_point);
                    for (int i = 0; i < num_point; i++) {
                        Point *point = new Point(rand() % (int)max_range, rand() % (int)max_range);
                        all_pts->x[i] = point->get_x_coord();
                        all_pts->y[i] = point->get_y_coord();
                    }
                    printf("Points initialized \n");
                }
                #pragma omp section
                {
                    printf("Creating clusters..\n");
                    clusters = init_cluster_random(num_cluster);
                    printf("Clusters initialized \n");
                }
            }
        }
    } else {
        clusters.resize(num_cluster, Cluster(0, 0));
    }

    // Broadcast cluster centroids to all ranks
    {
        vector<double> cx(num_cluster), cy(num_cluster);
        if (rank == 0) {
            for (int j = 0; j < num_cluster; j++) {
                cx[j] = clusters[j].get_x_coord();
                cy[j] = clusters[j].get_y_coord();
            }
        }
        MPI_Bcast(cx.data(), num_cluster, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Bcast(cy.data(), num_cluster, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (rank != 0) {
            for (int j = 0; j < num_cluster; j++) {
                clusters[j].set_x_coord(cx[j]);
                clusters[j].set_y_coord(cy[j]);
            }
        }
    }

    // STEP 3: Scatter points to all ranks (block distribution)
    vector<int> counts(num_ranks, 0), displs(num_ranks, 0);
    int base_size = num_point / num_ranks;
    int remainder  = num_point % num_ranks;
    for (int r = 0; r < num_ranks; r++) {
        counts[r] = base_size + (r < remainder ? 1 : 0);
        displs[r] = (r == 0) ? 0 : displs[r-1] + counts[r-1];
    }
    int local_n = counts[rank];
    PointCloud local_pts(local_n);

    // MPI_Scatterv: sendbuf, sendcounts[], displs[], sendtype, recvbuf, recvcount, recvtype, root, comm
    MPI_Scatterv((rank == 0) ? all_pts->x.data() : nullptr,
                  counts.data(), displs.data(), MPI_DOUBLE,
                  local_pts.x.data(), local_n, MPI_DOUBLE,
                  0, MPI_COMM_WORLD);

    MPI_Scatterv((rank == 0) ? all_pts->y.data() : nullptr,
                  counts.data(), displs.data(), MPI_DOUBLE,
                  local_pts.y.data(), local_n, MPI_DOUBLE,
                  0, MPI_COMM_WORLD);

    if (rank == 0) {
        delete all_pts;
        printf("Points scattered to %d ranks\n", num_ranks);
    }

    // STEP 4: Main K-Means iteration loop
    double time_init_end = MPI_Wtime();
    if (rank == 0)
        printf("Initialization time: %.3f seconds\n", time_init_end - time_start);

    int    iterations   = 0;
    double compute_time = 0.0;
    vector<double> reduce_buf(num_cluster * 2, 0.0);
    vector<double> global_buf(num_cluster * 2, 0.0);
    vector<int>    size_buf(num_cluster, 0), global_size(num_cluster, 0);

    if (rank == 0) printf("Starting iterations...\n");

    while (iterations < max_iterations) {
        iterations++;
        double t0 = MPI_Wtime();

        // Reset cluster accumulators on ALL ranks
        for (int k = 0; k < num_cluster; k++)
            clusters[k].free_point();

        compute_distance(local_pts, clusters);

        // Pack local accumulators into buffer for MPI_Reduce
        for (int k = 0; k < num_cluster; k++) {
            reduce_buf[2*k]     = clusters[k].get_new_x_coord();
            reduce_buf[2*k + 1] = clusters[k].get_new_y_coord();
            size_buf[k]          = clusters[k].get_accum_size();
        }

        MPI_Reduce(reduce_buf.data(), global_buf.data(),
                    num_cluster * 2, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(size_buf.data(), global_size.data(),
                    num_cluster, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);

        // Rank 0: update clusters, check convergence
        int conv_int = 0;
        if (rank == 0) {
            for (int k = 0; k < num_cluster; k++) {
                clusters[k].set_accumulators(global_buf[2*k],
                                             global_buf[2*k+1],
                                             global_size[k]);
            }
            bool local_conv = update_clusters(clusters);
            conv_int = local_conv ? 1 : 0;

            // Prepare new centroids for broadcast
            for (int k = 0; k < num_cluster; k++) {
                global_buf[2*k]     = clusters[k].get_x_coord();
                global_buf[2*k + 1] = clusters[k].get_y_coord();
            }
        }

        // Broadcast convergence flag and new centroids
        MPI_Bcast(&conv_int, 1, MPI_INT, 0, MPI_COMM_WORLD);
        MPI_Bcast(global_buf.data(), num_cluster * 2, MPI_DOUBLE, 0, MPI_COMM_WORLD);

        // All ranks update their local cluster objects
        if (rank != 0) {
            for (int k = 0; k < num_cluster; k++) {
                clusters[k].set_x_coord(global_buf[2*k]);
                clusters[k].set_y_coord(global_buf[2*k + 1]);
            }
        }

        double t1 = MPI_Wtime();
        compute_time += (t1 - t0);

        if (rank == 0)
            printf("Iteration %d done (%.3f s)\n", iterations, t1 - t0);

        if (conv_int == 0) {
            if (rank == 0) printf("Converged after %d iterations\n", iterations);
            break;
        }
    }

    double time_end = MPI_Wtime();
    if (rank == 0) {
        printf("\nResults:\n");
        printf("  Iterations: %d\n", iterations);
        printf("  Total time: %.3f seconds\n", time_end - time_start);
        printf("  Compute time: %.3f seconds\n", compute_time);
        if (iterations > 0)
        printf("  Time per iteration: %.3f seconds\n", compute_time / iterations);
    }

    // Optional verification output: write results to files for cross-run comparison
    const char* ver_flag = getenv("VERIF");
    if (ver_flag != nullptr) {
        std::ofstream fout("mpi_result.txt");
        if (fout.good()) {
            fout << "iterations " << iterations << "\n";
            fout << "total_time " << (time_end - time_start) << "\n";
            fout << "compute_time " << compute_time << "\n";
            fout << "centroids\n";
            for (int k = 0; k < num_cluster; k++) {
                fout << clusters[k].get_x_coord() << " " << clusters[k].get_y_coord() << "\n";
            }
            fout.close();
        }
    }

    // STEP 5: Optional visualization (rank 0 gathers all points)
    try {
        if (rank == 0) printf("Drawing chart...\n");
        draw_chart_gnu(local_pts, rank, num_ranks, counts, displs);
    } catch (int e) {
        if (rank == 0) printf("Chart not available, gnuplot not found\n");
    }

    MPI_Finalize();
    return 0;
}

// compute_distance: baseline-compatible OpenMP distance loop on local points
void compute_distance(PointCloud &pts, vector<Cluster> &clusters) {
    unsigned long points_size   = pts.size;
    unsigned long clusters_size = clusters.size();

#pragma omp parallel default(shared) firstprivate(points_size, clusters_size)
    {
#pragma omp for schedule(static)
        for (unsigned long i = 0; i < points_size; i++) {
            double px = pts.x[i];
            double py = pts.y[i];

            double min_distance = sqrt(pow(px - clusters[0].get_x_coord(), 2) +
                                       pow(py - clusters[0].get_y_coord(), 2));
            int min_index = 0;

            for (unsigned long j = 1; j < clusters_size; j++) {
                double distance = sqrt(pow(px - clusters[j].get_x_coord(), 2) +
                                       pow(py - clusters[j].get_y_coord(), 2));
                if (distance < min_distance) {
                    min_distance = distance;
                    min_index = (int)j;
                }
            }

            pts.cluster_id[i] = min_index;
            clusters[min_index].add_point(px, py, 1);
        }
    }
}

// update_clusters: Epsilon-based convergence check
bool update_clusters(vector<Cluster> &clusters) {
    bool conv = false;
    for (size_t i = 0; i < clusters.size(); i++) {
        conv = update_cluster_exact(clusters[i]);
    }
    return conv;
}

// draw_chart_gnu: Gather all points to rank 0 for visualization
void draw_chart_gnu(PointCloud &pts, int rank, int num_ranks,
                    const vector<int> &counts, const vector<int> &displs) {
    int total_n = 0;
    for (int r = 0; r < num_ranks; r++) total_n += counts[r];

    vector<double> all_x, all_y;
    vector<int>    all_id;

    if (rank == 0) {
        all_x.resize(total_n);
        all_y.resize(total_n);
        all_id.resize(total_n);
    }

    // MPI_Gatherv: sendbuf, sendcount, sendtype, recvbuf, recvcounts[], displs[], recvtype, root, comm
    MPI_Gatherv(pts.x.data(), pts.size, MPI_DOUBLE,
                 (rank == 0) ? all_x.data() : nullptr,
                 counts.data(), displs.data(), MPI_DOUBLE,
                 0, MPI_COMM_WORLD);
    MPI_Gatherv(pts.y.data(), pts.size, MPI_DOUBLE,
                 (rank == 0) ? all_y.data() : nullptr,
                 counts.data(), displs.data(), MPI_DOUBLE,
                 0, MPI_COMM_WORLD);
    MPI_Gatherv(pts.cluster_id.data(), pts.size, MPI_INT,
                 (rank == 0) ? all_id.data() : nullptr,
                 counts.data(), displs.data(), MPI_INT,
                 0, MPI_COMM_WORLD);

    if (rank == 0) {
        ofstream outfile("data.txt");
        for (int i = 0; i < total_n; i++)
            outfile << all_x[i] << " " << all_y[i] << " " << all_id[i] << "\n";
        outfile.close();
        // Plot only if gnuplot is available
        if (system("command -v gnuplot > /dev/null 2>&1") == 0) {
            int plotting_ret = system("gnuplot -p -e \"plot 'data.txt' using 1:2:3 with points palette notitle\"");
            (void)plotting_ret;
        }
        remove("data.txt");
    }
}
