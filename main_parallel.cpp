#include <iostream>
#include <cmath>
#include <fstream>
#include <chrono>
#include "Point.h"
#include "Cluster.h"
#include <omp.h>

using namespace std;
using namespace std::chrono;

double max_range = 100000;
int num_point = 500000;
int num_cluster = 20;
int max_iterations = 20;

vector<Point> init_point(int num_point);
vector<Cluster> init_cluster(int num_cluster);
void compute_distance(vector<Point> &points, vector<Cluster> &clusters);
double euclidean_dist(Point point, Cluster cluster);
bool update_clusters(vector<Cluster> &clusters);
void draw_chart_gnu(vector<Point> &points);

int main() {

    printf("Number of points %d\n", num_point);
    printf("Number of clusters %d\n", num_cluster);
    printf("Number of processors: %d\n", omp_get_num_procs());

    srand(int(time(NULL)));

    double time_point1 = omp_get_wtime();
    printf("Starting initialization..\n");

    vector<Point> points;
    vector<Cluster> clusters;

    //The Cluster Initialization and the Point initialization are in parallel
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
    double duration = time_point2 - time_point1;

    printf("Points and clusters generated in: %f seconds\n", duration);

    bool conv = true;
    int iterations = 0;

    printf("Starting iterate...\n");

    //The algorithm stops when iterations > max_iteration or when the clusters didn't move
    while(conv && iterations < max_iterations){

        iterations ++;

        compute_distance(points, clusters);

        conv = update_clusters(clusters);

        printf("Iteration %d done \n", iterations);

    }

    double time_point3 = omp_get_wtime();
    duration = time_point3 - time_point2;

    printf("Number of iterations: %d, total time: %f seconds, time per iteration: %f seconds\n",
           iterations, duration, duration/iterations);

    try{
        printf("Drawing the chart...\n");
        draw_chart_gnu(points);
    }catch(int e){
        printf("Chart not available, gnuplot not found");
    }

    return 0;


}

//Initialize num_point Points
vector<Point> init_point(int num_point){

    vector<Point> points(num_point);
    Point *ptr = &points[0];


    for(int i = 0; i < num_point; i++){

        Point* point = new Point(rand() % (int)max_range, rand() % (int)max_range);

        ptr[i] = *point;

    }

    return points;

}

//Initialize num_cluster Clusters
vector<Cluster> init_cluster(int num_cluster){

    vector<Cluster> clusters(num_cluster);
    Cluster* ptr = &clusters[0];

    for(int i = 0; i < num_cluster; i++){

        Cluster *cluster = new Cluster(rand() % (int) max_range, rand() % (int) max_range);

        ptr[i] = *cluster;

    }

    return clusters;
}

// For each Point, compute the distance to every Cluster and assign the Point
// to the nearest one.
//
// CHANGE — Thread-local accumulators (Task 1):
//   The original code called clusters[min_index].add_point() inside the
//   parallel loop, which required #pragma omp atomic on every field write.
//   Those atomics serialise all threads whenever two threads pick the same
//   cluster, which kills scalability beyond 2 cores.
//
//   Fix: each thread keeps its own private copy of the per-cluster sums
//   (local_new_x, local_new_y, local_size).  No synchronisation is needed
//   during the parallel loop because no other thread touches that thread's
//   row.  After the loop a single serial reduction merges every thread's
//   row into the shared Cluster objects via add_point(), which now has no
//   atomics.

void compute_distance(vector<Point> &points, vector<Cluster> &clusters){

    int points_size   = (int)points.size();
    int clusters_size = (int)clusters.size();
    int num_threads   = omp_get_max_threads();

    // --- Allocate thread-local accumulator arrays (2D: [thread][cluster]) ---
    // Using flat vectors avoids VLAs and is cache-friendly.
    vector<double> local_new_x(num_threads * clusters_size, 0.0);
    vector<double> local_new_y(num_threads * clusters_size, 0.0);
    vector<int>    local_size (num_threads * clusters_size, 0);

    double min_distance;
    int    min_index;

#pragma omp parallel default(shared) private(min_distance, min_index) firstprivate(points_size, clusters_size)
    {
        int tid = omp_get_thread_num();           // this thread's row index
        int base = tid * clusters_size;           // offset into flat arrays

#pragma omp for schedule(static)
        for (int i = 0; i < points_size; i++) {

            Point &point = points[i];

            min_distance = euclidean_dist(point, clusters[0]);
            min_index    = 0;

            for (int j = 1; j < clusters_size; j++) {
                double distance = euclidean_dist(point, clusters[j]);
                if (distance < min_distance) {
                    min_distance = distance;
                    min_index    = j;
                }
            }

            point.set_cluster_id(min_index);

            // Write into THIS thread's private row — no atomic needed.
            local_new_x[base + min_index] += point.get_x_coord();
            local_new_y[base + min_index] += point.get_y_coord();
            local_size [base + min_index] += 1;
        }
    } // end parallel region

    // --- Serial reduction: merge all thread rows into global clusters ---
    for (int t = 0; t < num_threads; t++) {
        int base = t * clusters_size;
        for (int k = 0; k < clusters_size; k++) {
            if (local_size[base + k] > 0) {
                // add_point now takes raw doubles and has no atomics
                clusters[k].add_point(local_new_x[base + k],
                                      local_new_y[base + k],
                                      local_size [base + k]);
            }
        }
    }
}

double euclidean_dist(Point point, Cluster cluster){

    double distance = sqrt(pow(point.get_x_coord() - cluster.get_x_coord(),2) +
                           pow(point.get_y_coord() - cluster.get_y_coord(),2));

    return distance;
}

//For each cluster, update the coords. If only one cluster moves, conv will be TRUE
//A parallel for was chosen for each cluster with lastprivate=conv
bool update_clusters(vector<Cluster> &clusters){

    bool conv = false;

    for(int i = 0; i < clusters.size(); i++){
        conv = clusters[i].update_coords();
        clusters[i].free_point();
    }

    return conv;
}

//Draw point plot with gnuplot
void draw_chart_gnu(vector<Point> &points){

    ofstream outfile("data.txt");

    for(int i = 0; i < points.size(); i++){

        Point point = points[i];
        outfile << point.get_x_coord() << " " << point.get_y_coord() << " " << point.get_cluster_id() << std::endl;

    }

    outfile.close();
    system("gnuplot -p -e \"plot 'data.txt' using 1:2:3 with points palette notitle\"");
    remove("data.txt");

}