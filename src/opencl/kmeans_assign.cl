__kernel void assign_points(
    __global const float* x,
    __global const float* y,
    __global const float* cx,
    __global const float* cy,
    __global int* cluster_id,
    const int num_points,
    const int num_clusters)
{
    const int gid = get_global_id(0);
    const int gsize = get_global_size(0);

    for (int i = gid; i < num_points; i += gsize) {
        const float px = x[i];
        const float py = y[i];

        float dx = px - cx[0];
        float dy = py - cy[0];
        float min_dist = dx * dx + dy * dy;
        int min_idx = 0;

        for (int c = 1; c < num_clusters; ++c) {
            dx = px - cx[c];
            dy = py - cy[c];
            const float dist = dx * dx + dy * dy;
            if (dist < min_dist) {
                min_dist = dist;
                min_idx = c;
            }
        }

        cluster_id[i] = min_idx;
    }
}
