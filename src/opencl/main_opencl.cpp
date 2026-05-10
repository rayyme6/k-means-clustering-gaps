#if defined(__has_include)
#if __has_include(<CL/cl.h>)
#include <CL/cl.h>
#elif __has_include(<OpenCL/opencl.h>)
#include <OpenCL/opencl.h>
#else
#error "OpenCL headers not found. Install OpenCL development headers (e.g., ocl-icd-opencl-dev)."
#endif
#else
#include <CL/cl.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <ctime>
#include <vector>

#include <omp.h>

namespace {

struct PointCloud {
    std::vector<float> x;
    std::vector<float> y;
    std::vector<int> cluster_id;
    int size;

    explicit PointCloud(int n) : x(n), y(n), cluster_id(n, 0), size(n) {}
};

struct DeviceContext {
    cl_platform_id platform = nullptr;
    cl_device_id device = nullptr;
    cl_context context = nullptr;
    cl_command_queue queue = nullptr;
    cl_program program = nullptr;
    cl_kernel kernel = nullptr;
};

constexpr float kMaxRange = 100000.0f;

int get_env_or_default(const char* key, int fallback) {
    const char* value = std::getenv(key);
    if (!value || value[0] == '\0') {
        return fallback;
    }
    return std::atoi(value);
}

float random_coord() {
    return static_cast<float>(std::rand() % static_cast<int>(kMaxRange));
}

PointCloud init_points(int n) {
    PointCloud pts(n);
    for (int i = 0; i < n; ++i) {
        pts.x[i] = random_coord();
        pts.y[i] = random_coord();
    }
    return pts;
}

void init_clusters_kmeanspp(int k, const PointCloud& pts, std::vector<float>& cx, std::vector<float>& cy) {
    cx.clear();
    cy.clear();
    cx.reserve(k);
    cy.reserve(k);

    const int first = std::rand() % pts.size;
    cx.push_back(pts.x[first]);
    cy.push_back(pts.y[first]);

    std::vector<float> min_dist(pts.size, std::numeric_limits<float>::max());

    for (int c = 1; c < k; ++c) {
        const float last_x = cx.back();
        const float last_y = cy.back();

        double total = 0.0;
        for (int i = 0; i < pts.size; ++i) {
            const float dx = pts.x[i] - last_x;
            const float dy = pts.y[i] - last_y;
            const float d = dx * dx + dy * dy;
            if (d < min_dist[i]) {
                min_dist[i] = d;
            }
            total += static_cast<double>(min_dist[i]);
        }

        const double r = (static_cast<double>(std::rand()) / RAND_MAX) * total;
        double cumulative = 0.0;
        int chosen = pts.size - 1;
        for (int i = 0; i < pts.size; ++i) {
            cumulative += static_cast<double>(min_dist[i]);
            if (cumulative >= r) {
                chosen = i;
                break;
            }
        }

        cx.push_back(pts.x[chosen]);
        cy.push_back(pts.y[chosen]);
    }
}

std::string read_text_file(const std::string& path) {
    std::ifstream in(path);
    if (!in.is_open()) {
        return "";
    }
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

std::string load_kernel_source() {
    const char* candidate_paths[] = {
        "task5/kmeans_assign.cl",
        "kmeans_assign.cl",
    };

    for (const char* path : candidate_paths) {
        std::string src = read_text_file(path);
        if (!src.empty()) {
            return src;
        }
    }
    return "";
}

void print_build_log(cl_program program, cl_device_id device) {
    size_t log_size = 0;
    clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_size);
    std::vector<char> log(log_size + 1, '\0');
    clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, log_size, log.data(), nullptr);
    std::cerr << "OpenCL build log:\n" << log.data() << "\n";
}

std::string get_platform_name(cl_platform_id platform) {
    size_t n = 0;
    if (clGetPlatformInfo(platform, CL_PLATFORM_NAME, 0, nullptr, &n) != CL_SUCCESS || n == 0) {
        return "unknown-platform";
    }
    std::vector<char> buf(n + 1, '\0');
    if (clGetPlatformInfo(platform, CL_PLATFORM_NAME, n, buf.data(), nullptr) != CL_SUCCESS) {
        return "unknown-platform";
    }
    return std::string(buf.data());
}

std::string get_device_name(cl_device_id device) {
    size_t n = 0;
    if (clGetDeviceInfo(device, CL_DEVICE_NAME, 0, nullptr, &n) != CL_SUCCESS || n == 0) {
        return "unknown-device";
    }
    std::vector<char> buf(n + 1, '\0');
    if (clGetDeviceInfo(device, CL_DEVICE_NAME, n, buf.data(), nullptr) != CL_SUCCESS) {
        return "unknown-device";
    }
    return std::string(buf.data());
}

bool pick_device(cl_platform_id& platform_out, cl_device_id& device_out, std::string& platform_name, std::string& device_name) {
    cl_uint num_platforms = 0;
    if (clGetPlatformIDs(0, nullptr, &num_platforms) != CL_SUCCESS || num_platforms == 0) {
        return false;
    }

    std::vector<cl_platform_id> platforms(num_platforms);
    if (clGetPlatformIDs(num_platforms, platforms.data(), nullptr) != CL_SUCCESS) {
        return false;
    }

    const int env_platform = get_env_or_default("CL_PLATFORM_INDEX", -1);
    const int env_device = get_env_or_default("CL_DEVICE_INDEX", -1);

    if (env_platform >= 0 && env_platform < static_cast<int>(platforms.size())) {
        cl_platform_id p = platforms[env_platform];
        cl_uint dev_count = 0;
        clGetDeviceIDs(p, CL_DEVICE_TYPE_ALL, 0, nullptr, &dev_count);
        if (dev_count > 0) {
            std::vector<cl_device_id> devs(dev_count);
            clGetDeviceIDs(p, CL_DEVICE_TYPE_ALL, dev_count, devs.data(), nullptr);
            int selected = (env_device >= 0 && env_device < static_cast<int>(devs.size())) ? env_device : 0;
            platform_out = p;
            device_out = devs[selected];
            platform_name = get_platform_name(platform_out);
            device_name = get_device_name(device_out);
            return true;
        }
    }

    for (cl_platform_id p : platforms) {
        cl_uint gpu_count = 0;
        if (clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 0, nullptr, &gpu_count) != CL_SUCCESS || gpu_count == 0) {
            continue;
        }

        std::vector<cl_device_id> devs(gpu_count);
        if (clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, gpu_count, devs.data(), nullptr) != CL_SUCCESS) {
            continue;
        }

        platform_out = p;
        device_out = devs[0];
        platform_name = get_platform_name(platform_out);
        device_name = get_device_name(device_out);
        return true;
    }

    for (cl_platform_id p : platforms) {
        cl_uint cpu_count = 0;
        if (clGetDeviceIDs(p, CL_DEVICE_TYPE_CPU, 0, nullptr, &cpu_count) != CL_SUCCESS || cpu_count == 0) {
            continue;
        }

        std::vector<cl_device_id> devs(cpu_count);
        if (clGetDeviceIDs(p, CL_DEVICE_TYPE_CPU, cpu_count, devs.data(), nullptr) != CL_SUCCESS) {
            continue;
        }

        platform_out = p;
        device_out = devs[0];
        platform_name = get_platform_name(platform_out);
        device_name = get_device_name(device_out);
        return true;
    }

    return false;
}

bool setup_opencl(DeviceContext& dc) {
    std::string platform_name;
    std::string device_name;
    if (!pick_device(dc.platform, dc.device, platform_name, device_name)) {
        std::cerr << "No OpenCL device found.\n";
        return false;
    }

    cl_int err = CL_SUCCESS;
    dc.context = clCreateContext(nullptr, 1, &dc.device, nullptr, nullptr, &err);
    if (err != CL_SUCCESS || dc.context == nullptr) {
        std::cerr << "clCreateContext failed with error " << err << "\n";
        return false;
    }

#if CL_TARGET_OPENCL_VERSION >= 200
    dc.queue = clCreateCommandQueueWithProperties(dc.context, dc.device, nullptr, &err);
#else
    dc.queue = clCreateCommandQueue(dc.context, dc.device, 0, &err);
#endif
    if (err != CL_SUCCESS || dc.queue == nullptr) {
        std::cerr << "clCreateCommandQueue failed with error " << err << "\n";
        return false;
    }

    const std::string source = load_kernel_source();
    if (source.empty()) {
        std::cerr << "Could not load kernel source. Expected task5/kmeans_assign.cl.\n";
        return false;
    }

    const char* src_ptr = source.c_str();
    const size_t src_len = source.size();
    dc.program = clCreateProgramWithSource(dc.context, 1, &src_ptr, &src_len, &err);
    if (err != CL_SUCCESS || dc.program == nullptr) {
        std::cerr << "clCreateProgramWithSource failed with error " << err << "\n";
        return false;
    }

    err = clBuildProgram(dc.program, 1, &dc.device, "", nullptr, nullptr);
    if (err != CL_SUCCESS) {
        std::cerr << "clBuildProgram failed with error " << err << "\n";
        print_build_log(dc.program, dc.device);
        return false;
    }

    dc.kernel = clCreateKernel(dc.program, "assign_points", &err);
    if (err != CL_SUCCESS || dc.kernel == nullptr) {
        std::cerr << "clCreateKernel failed with error " << err << "\n";
        return false;
    }

    std::cout << "OpenCL platform: " << platform_name << "\n";
    std::cout << "OpenCL device:   " << device_name << "\n";
    return true;
}

void cleanup_opencl(DeviceContext& dc) {
    if (dc.kernel) clReleaseKernel(dc.kernel);
    if (dc.program) clReleaseProgram(dc.program);
    if (dc.queue) clReleaseCommandQueue(dc.queue);
    if (dc.context) clReleaseContext(dc.context);

    dc.kernel = nullptr;
    dc.program = nullptr;
    dc.queue = nullptr;
    dc.context = nullptr;
}

bool update_clusters_cpu(const PointCloud& pts, std::vector<float>& cx, std::vector<float>& cy, float epsilon) {
    const int num_clusters = static_cast<int>(cx.size());
    const int num_points = pts.size;
    const int num_threads = omp_get_max_threads();

    std::vector<float> local_sum_x(num_threads * num_clusters, 0.0f);
    std::vector<float> local_sum_y(num_threads * num_clusters, 0.0f);
    std::vector<int> local_count(num_threads * num_clusters, 0);

#pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        const int base = tid * num_clusters;

#pragma omp for schedule(static)
        for (int i = 0; i < num_points; ++i) {
            const int cid = pts.cluster_id[i];
            if (cid < 0 || cid >= num_clusters) {
                continue;
            }
            local_sum_x[base + cid] += pts.x[i];
            local_sum_y[base + cid] += pts.y[i];
            local_count[base + cid] += 1;
        }
    }

    std::vector<float> sum_x(num_clusters, 0.0f);
    std::vector<float> sum_y(num_clusters, 0.0f);
    std::vector<int> count(num_clusters, 0);

    for (int t = 0; t < num_threads; ++t) {
        const int base = t * num_clusters;
        for (int c = 0; c < num_clusters; ++c) {
            sum_x[c] += local_sum_x[base + c];
            sum_y[c] += local_sum_y[base + c];
            count[c] += local_count[base + c];
        }
    }

    bool moved = false;
    for (int c = 0; c < num_clusters; ++c) {
        if (count[c] == 0) {
            continue;
        }

        const float new_x = sum_x[c] / count[c];
        const float new_y = sum_y[c] / count[c];

        const bool cluster_moved =
            std::fabs(cx[c] - new_x) >= epsilon || std::fabs(cy[c] - new_y) >= epsilon;
        moved = moved || cluster_moved;

        cx[c] = new_x;
        cy[c] = new_y;
    }

    return moved;
}

bool run_assignment_kernel(
    DeviceContext& dc,
    cl_mem d_x,
    cl_mem d_y,
    cl_mem d_cx,
    cl_mem d_cy,
    cl_mem d_cluster_id,
    int num_points,
    int num_clusters,
    size_t local_size)
{
    cl_int err = CL_SUCCESS;

    err |= clSetKernelArg(dc.kernel, 0, sizeof(cl_mem), &d_x);
    err |= clSetKernelArg(dc.kernel, 1, sizeof(cl_mem), &d_y);
    err |= clSetKernelArg(dc.kernel, 2, sizeof(cl_mem), &d_cx);
    err |= clSetKernelArg(dc.kernel, 3, sizeof(cl_mem), &d_cy);
    err |= clSetKernelArg(dc.kernel, 4, sizeof(cl_mem), &d_cluster_id);
    err |= clSetKernelArg(dc.kernel, 5, sizeof(int), &num_points);
    err |= clSetKernelArg(dc.kernel, 6, sizeof(int), &num_clusters);
    if (err != CL_SUCCESS) {
        std::cerr << "clSetKernelArg failed with error " << err << "\n";
        return false;
    }

    size_t global_size = ((static_cast<size_t>(num_points) + local_size - 1) / local_size) * local_size;
    err = clEnqueueNDRangeKernel(dc.queue, dc.kernel, 1, nullptr, &global_size, &local_size, 0, nullptr, nullptr);
    if (err != CL_SUCCESS) {
        std::cerr << "clEnqueueNDRangeKernel failed with error " << err << "\n";
        return false;
    }

    err = clFinish(dc.queue);
    if (err != CL_SUCCESS) {
        std::cerr << "clFinish failed with error " << err << "\n";
        return false;
    }

    return true;
}

}  // namespace

int main(int argc, char** argv) {
    int num_points = (argc > 1) ? std::atoi(argv[1]) : get_env_or_default("NPOINTS", 500000);
    int num_clusters = (argc > 2) ? std::atoi(argv[2]) : get_env_or_default("NCLUSTERS", 20);
    int max_iterations = (argc > 3) ? std::atoi(argv[3]) : get_env_or_default("MAX_ITERS", 20);

    if (num_points <= 0 || num_clusters <= 0 || max_iterations <= 0) {
        std::cerr << "Invalid arguments. Usage: ./task5_opencl [num_points] [num_clusters] [max_iterations]\n";
        return 1;
    }

    std::srand(static_cast<unsigned>(std::time(nullptr)));

    std::cout << "Number of points:   " << num_points << "\n";
    std::cout << "Number of clusters: " << num_clusters << "\n";
    std::cout << "Max iterations:     " << max_iterations << "\n";
    std::cout << "OpenMP threads:     " << omp_get_max_threads() << "\n";

    const double t0 = omp_get_wtime();
    PointCloud points = init_points(num_points);

    std::vector<float> cx;
    std::vector<float> cy;
    init_clusters_kmeanspp(num_clusters, points, cx, cy);
    const double t1 = omp_get_wtime();
    std::cout << "Initialization time: " << (t1 - t0) << " s\n";

    DeviceContext dc;
    if (!setup_opencl(dc)) {
        cleanup_opencl(dc);
        return 2;
    }

    cl_int err = CL_SUCCESS;
    cl_mem d_x = clCreateBuffer(dc.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                sizeof(float) * points.x.size(), points.x.data(), &err);
    if (err != CL_SUCCESS) {
        std::cerr << "clCreateBuffer(d_x) failed: " << err << "\n";
        cleanup_opencl(dc);
        return 3;
    }

    cl_mem d_y = clCreateBuffer(dc.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                sizeof(float) * points.y.size(), points.y.data(), &err);
    if (err != CL_SUCCESS) {
        std::cerr << "clCreateBuffer(d_y) failed: " << err << "\n";
        clReleaseMemObject(d_x);
        cleanup_opencl(dc);
        return 3;
    }

    cl_mem d_cx = clCreateBuffer(dc.context, CL_MEM_READ_ONLY,
                                 sizeof(float) * cx.size(), nullptr, &err);
    cl_mem d_cy = clCreateBuffer(dc.context, CL_MEM_READ_ONLY,
                                 sizeof(float) * cy.size(), nullptr, &err);
    cl_mem d_cluster_id = clCreateBuffer(dc.context, CL_MEM_WRITE_ONLY,
                                         sizeof(int) * points.cluster_id.size(), nullptr, &err);
    if (err != CL_SUCCESS || !d_cx || !d_cy || !d_cluster_id) {
        std::cerr << "clCreateBuffer(centroids/cluster_id) failed: " << err << "\n";
        if (d_cx) clReleaseMemObject(d_cx);
        if (d_cy) clReleaseMemObject(d_cy);
        if (d_cluster_id) clReleaseMemObject(d_cluster_id);
        clReleaseMemObject(d_x);
        clReleaseMemObject(d_y);
        cleanup_opencl(dc);
        return 3;
    }

    size_t local_size = static_cast<size_t>(get_env_or_default("CL_LOCAL_SIZE", 256));
    if (local_size == 0) {
        local_size = 256;
    }
    const float epsilon = 1e-2f;

    bool moved = true;
    int iterations = 0;
    const double t2 = omp_get_wtime();

    while (moved && iterations < max_iterations) {
        ++iterations;

        err = clEnqueueWriteBuffer(dc.queue, d_cx, CL_TRUE, 0, sizeof(float) * cx.size(), cx.data(), 0, nullptr, nullptr);
        err |= clEnqueueWriteBuffer(dc.queue, d_cy, CL_TRUE, 0, sizeof(float) * cy.size(), cy.data(), 0, nullptr, nullptr);
        if (err != CL_SUCCESS) {
            std::cerr << "clEnqueueWriteBuffer(centroids) failed: " << err << "\n";
            break;
        }

        if (!run_assignment_kernel(dc, d_x, d_y, d_cx, d_cy, d_cluster_id, num_points, num_clusters, local_size)) {
            break;
        }

        err = clEnqueueReadBuffer(dc.queue, d_cluster_id, CL_TRUE, 0,
                                  sizeof(int) * points.cluster_id.size(), points.cluster_id.data(),
                                  0, nullptr, nullptr);
        if (err != CL_SUCCESS) {
            std::cerr << "clEnqueueReadBuffer(cluster_id) failed: " << err << "\n";
            break;
        }

        moved = update_clusters_cpu(points, cx, cy, epsilon);
        std::cout << "Iteration " << iterations << " done\n";
    }

    const double t3 = omp_get_wtime();
    const double iter_time = t3 - t2;

    if (iterations > 0) {
        std::cout << "Iterations: " << iterations
                  << ", total time: " << iter_time
                  << " s, time/iter: " << (iter_time / iterations) << " s\n";
    } else {
        std::cout << "No iteration completed.\n";
    }

    clReleaseMemObject(d_cluster_id);
    clReleaseMemObject(d_cy);
    clReleaseMemObject(d_cx);
    clReleaseMemObject(d_y);
    clReleaseMemObject(d_x);
    cleanup_opencl(dc);

    return 0;
}
