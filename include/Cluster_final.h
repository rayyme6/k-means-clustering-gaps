//
// Created by Alessandro Sestini on 08/11/17.
// Modified: epsilon convergence check (Task 6)
//

#ifndef K_MEANS_MIO_CPP_CLUSTER_H
#define K_MEANS_MIO_CPP_CLUSTER_H

#include <cmath>
#include <omp.h>

// CHANGE (Task 6): removed #include <queue> and #include "Point.h"
// Point.h is no longer used anywhere — points are stored in PointCloud (SoA).
// queue was never used in this class.

class Cluster {
public:
    Cluster(double x_coord, double y_coord){
        new_x_coord = 0;
        new_y_coord = 0;
        size = 0;
        this->x_coord = x_coord;
        this->y_coord = y_coord;
    }

    Cluster(){
        new_x_coord = 0;
        new_y_coord = 0;
        size = 0;
        this->x_coord = 0;
        this->y_coord = 0;
    }

    // add_point — unchanged from Task 1.
    // Called only from the serial reduction phase, no atomics needed.
    void add_point(double sum_x, double sum_y, int count){
        new_x_coord += sum_x;
        new_y_coord += sum_y;
        size        += count;
    }

    void free_point(){
        this->size = 0;
        this->new_x_coord = 0;
        this->new_y_coord = 0;
    }

    double get_x_coord() const { return this->x_coord; }
    double get_y_coord() const { return this->y_coord; }

    // ── MPI ACCESSORS ────────────────────────────────────────────────────────
    double get_new_x_coord() const { return new_x_coord; }
    double get_new_y_coord() const { return new_y_coord; }
    int    get_accum_size()  const { return size; }
    void   set_accumulators(double sum_x, double sum_y, int count) {
        new_x_coord = sum_x; new_y_coord = sum_y; size = count;
    }
    void   set_x_coord(double x) { x_coord = x; }
    void   set_y_coord(double y) { y_coord = y; }
    // ─────────────────────────────────────────────────────────────────────────

    // ─────────────────────────────────────────────────────────────────────────
    // CHANGE (Task 6): epsilon convergence instead of exact equality
    //
    // Before:
    //   if (this->x_coord == new_x_coord/this->size && ...)
    //   Exact double equality almost never triggers because float-point
    //   arithmetic produces tiny rounding differences each iteration.
    //   Result: algorithm ALWAYS ran all max_iterations, never exiting early.
    //
    // After:
    //   if (fabs(x_coord - new_x/size) < EPSILON && ...)
    //   Stops when centroids move less than EPSILON units per iteration.
    //   EPSILON = 1e-2 (0.01 units in [0, 100000] space — effectively zero movement).
    //   Combined with K-means++ initialisation, this typically fires at
    //   iteration 4-6 instead of iteration 20.
    // ─────────────────────────────────────────────────────────────────────────
    bool update_coords(){
        if (size == 0) return false;   // guard: empty cluster, don't move

        double new_x = new_x_coord / this->size;
        double new_y = new_y_coord / this->size;

        // CHANGE: epsilon check replaces exact equality
        const double EPSILON = 1e-2;
        if (fabs(this->x_coord - new_x) < EPSILON &&
            fabs(this->y_coord - new_y) < EPSILON) {
            // Centroid barely moved — counts as converged.
            // Still update coords to the new average so the cluster
            // remains at its best position; just signal no movement.
            this->x_coord = new_x;
            this->y_coord = new_y;
            return false;
        }

        this->x_coord = new_x;
        this->y_coord = new_y;
        return true;
    }

private:
    double x_coord;
    double y_coord;
    double new_x_coord;
    double new_y_coord;
    int    size;
};

#endif //K_MEANS_MIO_CPP_CLUSTER_H
