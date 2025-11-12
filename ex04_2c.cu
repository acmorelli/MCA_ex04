#include "cuda_errchk.hpp"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdio.h>
#include <cmath>
#include <iostream>
#include <vector>
#include <timer.hpp>
#include <algorithm>
#include <iomanip>

__inline__ __device__ double warp_shuffle_red(double val) {
    for (int i = 16; i > 0; i /= 2)
        val += __shfl_down_sync(0xffffffff, val, i);
    return val;
}

__global__ void mdot8(double* x, double** y_batch, const int N, double* out) {
    // x has length N (and each y_batchn too)
    double dot_per_unit[8] = {0.0};
    size_t global_id = blockIdx.x * blockDim.x + threadIdx.x;

    for ( size_t i = global_id; i<N; i += blockDim.x * gridDim.x) // thread 1 gets first element of each block
    {
        //  i need to compute 8 dot products concrentlly. 
        double val_x = x[i];
        // loop for k (size of the batch to that computes dot product in parallel)
        #pragma unroll // compiler extends each line
        for (int k =0; k<8; ++k)
            dot_per_unit[k] += val_x * y_batch[k][i]; // unit now is dot per thread
    }

    // reduction per warp
    #pragma unroll
    for (int k=0; k<8; k++) 
    {
        dot_per_unit[k] = warp_shuffle_red(dot_per_unit[k]);
    }

    // master writes to global memory
    if ((threadIdx.x & 31) == 0) {
        #pragma unroll
        for (int k = 0; k < 8; ++k)
            atomicAdd(&out[k], dot_per_unit[k]);
    }


}
int main(void)
{
    const size_t N = 100000;
    const size_t K = 16;
 
    //
    // allocate host memory:
    //
    std::cout << "Allocating host arrays..." << std::endl;
    double  *x = (double*)malloc(sizeof(double) * N);
    double **y = (double**)malloc(sizeof(double*) * K);
    for (size_t i=0; i<K; ++i) {
      y[i] = (double*)malloc(sizeof(double) * N);
    }
    double *results  = (double*)malloc(sizeof(double) * K);
    double *results2 = (double*)malloc(sizeof(double) * K);   // added back (used for GPU results)
 
    //
    // allocate device memory
    //
    std::cout << "Allocating CUDA arrays..." << std::endl;
    double *cuda_x; CUDA_ERRCHK(cudaMalloc( (void **)(&cuda_x), sizeof(double)*N));
    double **cuda_y = (double**)malloc(sizeof(double*) * K);  // storing CUDA pointers on host!
    for (size_t i=0; i<K; ++i) {
      CUDA_ERRCHK(cudaMalloc( (void **)(&cuda_y[i]), sizeof(double)*N));
    }

    // allocate results on device
    double *cuda_results;
    CUDA_ERRCHK(cudaMalloc((void**)&cuda_results, sizeof(double) * K));
    CUDA_ERRCHK(cudaMemset(cuda_results, 0, sizeof(double) * K));

    // device copy of cuda_y pointer array
    double **cuda_y_ptrs;
    CUDA_ERRCHK(cudaMalloc((void**)&cuda_y_ptrs, sizeof(double*) * K));
    CUDA_ERRCHK(cudaMemcpy(cuda_y_ptrs, cuda_y, sizeof(double*) * K, cudaMemcpyHostToDevice));
 
    //
    // fill host arrays with values
    //
    for (size_t j=0; j<N; ++j) {
      x[j] = 1 + j%K;
    }
    for (size_t i=0; i<K; ++i) {
      for (size_t j=0; j<N; ++j) {
        y[i][j] = 1.0 + rand() / (1.1 * (double)RAND_MAX);
      }
    }
 
    //
    // Reference calculation on CPU:
    //
    for (size_t i=0; i<K; ++i) {
      results[i] = 0;
      results2[i] = 0;
      for (size_t j=0; j<N; ++j) {
        results[i] += x[j] * y[i][j];
      }
    }    
   
    //
    // Copy data to GPU
    //
    std::cout << "Copying data to GPU..." << std::endl;
    CUDA_ERRCHK(cudaMemcpy(cuda_x, x, sizeof(double)*N, cudaMemcpyHostToDevice));
    for (size_t i=0; i<K; ++i) {
      CUDA_ERRCHK(cudaMemcpy(cuda_y[i], y[i], sizeof(double)*N, cudaMemcpyHostToDevice));
    }
 
    //
    // allocate mem and copy for the batches
    std::vector<double**> batch_ptrs(K / 8);

    for (size_t batch = 0; batch < K; batch += 8) {
        double* batch_host[8];
        for (int k = 0; k < 8; ++k)
            batch_host[k] = cuda_y[batch + k];  // 8 actual device pointers

        double** batch_dev;
        CUDA_ERRCHK(cudaMalloc(&batch_dev, 8 * sizeof(double*)));
        CUDA_ERRCHK(cudaMemcpy(batch_dev, batch_host, 8 * sizeof(double*), cudaMemcpyHostToDevice));

        batch_ptrs[batch / 8] = batch_dev; // store device pointer array for reuse
    }
    //
    
    Timer timer;
    std::vector<double> timings;
    const int magic_number = 7;
    const int warmup = 2;
    int threads = 256;
    int blocks = 512;
    std::cout << "Untimed warm up loop over K.." << std::endl;

    // ------------- warm up ----------------
    for (int w = 0; w < warmup; ++w) {

        CUDA_ERRCHK(cudaMemset(cuda_results, 0, sizeof(double) * K));
        CUDA_ERRCHK(cudaDeviceSynchronize());

        for (size_t batch = 0; batch < K / 8; ++batch) {
            mdot8<<<blocks, threads>>>(cuda_x, batch_ptrs[batch], N,
                                       cuda_results + batch * 8);
        }

        CUDA_ERRCHK(cudaGetLastError());
        CUDA_ERRCHK(cudaDeviceSynchronize());
    }

    // ---------------- timed --------------------
    std::cout << "Timed warm up loop over K dot products in batches of 8" << std::endl;
    
    for (int r = 0; r < magic_number; ++r) {
        CUDA_ERRCHK(cudaMemset(cuda_results, 0, sizeof(double) * K));
        CUDA_ERRCHK(cudaDeviceSynchronize());

        timer.reset(); 

        for (size_t batch = 0; batch < K / 8; ++batch) {
            mdot8<<<blocks, threads>>>(cuda_x, batch_ptrs[batch], N,
                                       cuda_results + batch * 8);
        }

        CUDA_ERRCHK(cudaGetLastError());
        CUDA_ERRCHK(cudaDeviceSynchronize());  
        timings.push_back(timer.get());
    }

    std::sort(timings.begin(), timings.end());
    double median_time = timings[magic_number / 2];
    std::cout << std::fixed << std::setprecision(6)
          << "Median kernel time (ms): " << median_time * 1000 << std::endl;


    //
    // Compare results
    //
    std::cout << "Copying results back to host..." << std::endl;
    CUDA_ERRCHK(cudaMemcpy(results2, cuda_results, sizeof(double) * K, cudaMemcpyDeviceToHost));
    for (size_t i=0; i<K; ++i) {
      std::cout << results[i] << " on CPU, " << results2[i]
                << " on GPU. Relative difference: "
                << fabs(results[i] - results2[i]) / results[i] << std::endl;
    }
 
    //
    // Clean up:
    //
    std::cout << "Cleaning up..." << std::endl;
    free(x);
    CUDA_ERRCHK(cudaFree(cuda_x));
    for (auto ptr : batch_ptrs)
        CUDA_ERRCHK(cudaFree(ptr));
    for (size_t i=0; i<K; ++i) {
      free(y[i]);
      CUDA_ERRCHK(cudaFree(cuda_y[i]));
    }
    free(y);
    free(cuda_y);

    CUDA_ERRCHK(cudaFree(cuda_y_ptrs));
    CUDA_ERRCHK(cudaFree(cuda_results));
 
    free(results);
    free(results2);
 
    return 0;
}
