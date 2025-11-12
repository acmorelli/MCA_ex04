#include "cuda_errchk.hpp"
#include "timer.hpp"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <iostream>
#include <vector>
#include <algorithm>
#include <iomanip>
#include <cmath>
 
// ---- device helpers --------------------------------------------------
__inline__ __device__ double warp_shuffle_red(double val) {
    for (int i = 16; i > 0; i >>= 1)
        val += __shfl_down_sync(0xffffffff, val, i);
    return val;
}
 
// ---- mdot8 kernel ----------------------------------------------------
__global__ void mdot8(double* x, double** y_batch, const int N, double* out) {
    double dot_per_unit[8] = {0.0};
    size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
 
    for (size_t i = gid; i < N; i += blockDim.x * gridDim.x) {
        double vx = x[i];
        #pragma unroll
        for (int k = 0; k < 8; ++k)
            dot_per_unit[k] += vx * y_batch[k][i];
    }
 
    #pragma unroll
    for (int k = 0; k < 8; ++k)
        dot_per_unit[k] = warp_shuffle_red(dot_per_unit[k]);
 
    if ((threadIdx.x & 31) == 0) {
        #pragma unroll
        for (int k = 0; k < 8; ++k)
            atomicAdd(&out[k], dot_per_unit[k]);
    }
}
 
// ---- benchmark driver ------------------------------------------------
void run_mdot8_test(int N, int K) {
    std::cout << std::fixed << std::setprecision(6);
    int blocks = 512, threads = 256;
    std::vector<double> h_x(N);
    for (int i = 0; i < N; ++i) h_x[i] = (i % 100 == 0) ? 0.0 : double(i % 10 - 5);
 
    // host-side y arrays
    std::vector<std::vector<double>> h_y(K, std::vector<double>(N));
    for (int k = 0; k < K; ++k)
        for (int i = 0; i < N; ++i)
            h_y[k][i] = 1.0 + 0.01 * ((i + k) % 5);
 
    // device allocations
    double *d_x, *d_results;
    CUDA_ERRCHK(cudaMalloc(&d_x, N * sizeof(double)));
    CUDA_ERRCHK(cudaMemcpy(d_x, h_x.data(), N * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_ERRCHK(cudaMalloc(&d_results, K * sizeof(double)));
    CUDA_ERRCHK(cudaMemset(d_results, 0, K * sizeof(double)));
 
    std::vector<double*> d_y(K);
    for (int k = 0; k < K; ++k) {
        CUDA_ERRCHK(cudaMalloc(&d_y[k], N * sizeof(double)));
        CUDA_ERRCHK(cudaMemcpy(d_y[k], h_y[k].data(), N * sizeof(double), cudaMemcpyHostToDevice));
    }
 
    // build device-side batch pointers
    std::vector<double**> batch_ptrs(K / 8);
    for (int base = 0; base < K; base += 8) {
        double* host_batch[8];
        for (int k = 0; k < 8; ++k) host_batch[k] = d_y[base + k];
        double** dev_batch;
        CUDA_ERRCHK(cudaMalloc(&dev_batch, 8 * sizeof(double*)));
        CUDA_ERRCHK(cudaMemcpy(dev_batch, host_batch, 8 * sizeof(double*), cudaMemcpyHostToDevice));
        batch_ptrs[base / 8] = dev_batch;
    }
 
    // ---- timing
    Timer t;
    const int reps = 5;
    std::vector<double> times;
    for (int r = 0; r < reps; ++r) {
        CUDA_ERRCHK(cudaMemset(d_results, 0, K * sizeof(double)));
        t.reset();
        for (int batch = 0; batch < K / 8; ++batch)
            mdot8<<<blocks, threads>>>(d_x, batch_ptrs[batch], N, d_results + batch * 8);
        CUDA_ERRCHK(cudaDeviceSynchronize());
        times.push_back(t.get());
    }
    std::sort(times.begin(), times.end());
    double median = times[reps / 2] * 1000.0; // ms
 
    std::cout << "mdot8," << N << "," << K << "," << median << std::endl;
 
    // cleanup
    for (auto p : batch_ptrs) cudaFree(p);
    for (auto p : d_y) cudaFree(p);
    cudaFree(d_results);
    cudaFree(d_x);
}
 
// ---- main benchmark sweep --------------------------------------------
int main() {
    std::cout << "variant,N,K,time_ms\n";
    std::vector<int> Ns = {1000, 10000, 100000, 1000000};
    std::vector<int> Ks = {8, 16, 24, 32};
    for (int N : Ns)
        for (int K : Ks)
            run_mdot8_test(N, K);
    return 0;
}