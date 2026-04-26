#include "../../kernels/kernels.h"
#include "../../ops/ops.h"
#include "../bench.h"
#include <chrono>
#include <cstddef>
#include <cuda_runtime.h>
#include <iostream>

int main() {
  cudaFree(0);

  std::size_t shape[] = {1000, 1000};
  Matrix m1 = init_matrix(shape, 2);
  Matrix m2 = init_matrix(shape, 2);
  Matrix sum = init_matrix(shape, 2);
  fill_matrix(m1);
  fill_matrix(m2);

  cudaMalloc(&m1.d_data, m1.size * sizeof(float));
  cudaMalloc(&m2.d_data, m2.size * sizeof(float));
  cudaMalloc(&sum.d_data, sum.size * sizeof(float));
  cudaMemcpy(m1.d_data, m1.data, m1.size * sizeof(float),
             cudaMemcpyHostToDevice);
  cudaMemcpy(m2.d_data, m2.data, m2.size * sizeof(float),
             cudaMemcpyHostToDevice);

  dim3 dimBlock(32, 32);
  dim3 dimGrid((m1.shape[0] + 31) / 32, (m1.shape[1] + 31) / 32);

  auto t0 = std::chrono::high_resolution_clock::now();
  cu_add_2d<<<dimGrid, dimBlock>>>(m1.d_data, m2.d_data, sum.d_data,
                                   m2.shape[0]);
  cudaError_t err = cudaDeviceSynchronize();
  auto t1 = std::chrono::high_resolution_clock::now();
  if (err != cudaSuccess) {
    std::cerr << "CUDA error: " << cudaGetErrorString(err) << std::endl;
    return 1;
  }

  cudaMemcpy(sum.data, sum.d_data, sum.size * sizeof(float),
             cudaMemcpyDeviceToHost);
  report("cuda add_2d",
         std::chrono::duration<double, std::milli>(t1 - t0).count());

  cudaFree(m1.d_data);
  cudaFree(m2.d_data);
  cudaFree(sum.d_data);
  free_matrix(m1);
  free_matrix(m2);
  free_matrix(sum);
}
