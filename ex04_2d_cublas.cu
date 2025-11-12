#include "cuda_errchk.hpp"
#include "timer.hpp"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <iostream>
#include <vector>
#include <algorithm>
#include <iomanip>
 
void run_cublas_test(int N, int K) {
    std::cout << std::fixed << std::setprecision(6);
    std::vector<double> h_x(N);
    for (int i = 0; i < N; ++i) h_x[i] = (i % 100 == 0) ? 0.0 : double(i % 10 - 5);
 
    std::vector<std::vector<double>> h_y(K, std::vector<double>(N));
    for (int k = 0; k < K; ++k)
        for (int i = 0; i < N; ++i)
            h_y[k][i] = 1.0 + 0.01 * ((i + k) % 5);
 
    double *d_x;
    CUDA_ERRCHK(cudaMalloc(&d_x, N * sizeof(double)));
    CUDA_ERRCHK(cudaMemcpy(d_x, h_x.data(), N * sizeof(double), cudaMemcpyHostToDevice));
 
    std::vector<double*> d_y(K);
    for (int k = 0; k < K; ++k) {
        CUDA_ERRCHK(cudaMalloc(&d_y[k], N * sizeof(double)));
        CUDA_ERRCHK(cudaMemcpy(d_y[k], h_y[k].data(), N * sizeof(double), cudaMemcpyHostToDevice));
    }
 
    std::vector<double> h_res(K);
    double *d_res = nullptr;
    CUDA_ERRCHK(cudaMalloc(&d_res, K * sizeof(double)));
 
    cublasHandle_t handle;
    cublasCreate(&handle);
 
    Timer t;
    const int reps = 5;
    std::vector<double> times;
    for (int r = 0; r < reps; ++r) {
        t.reset();
        for (int k = 0; k < K; ++k)
            cublasDdot(handle, N, d_x, 1, d_y[k], 1, &h_res[k]);
        times.push_back(t.get());
    }
    std::sort(times.begin(), times.end());
    double median = times[reps / 2] * 1000.0; // ms
 
    std::cout << "cublasDdot," << N << "," << K << "," << median << std::endl;
 
    cublasDestroy(handle);
    cudaFree(d_x);
    for (auto p : d_y) cudaFree(p);
    cudaFree(d_res);
}
 
int main() {
    std::cout << "variant,N,K,time_ms\n";
    std::vector<int> Ns = {1000, 10000, 100000, 1000000};
    std::vector<int> Ks = {8, 16, 24, 32};
    for (int N : Ns)
        for (int K : Ks)
            run_cublas_test(N, K);
    return 0;
}