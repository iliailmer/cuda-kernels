#include "../../kernels/kernels.h"
#include "../../ops/ops.h"
#include "../bench.h"
#include <chrono>
#include <cstddef>
#include <cuda_runtime.h>
#include <iostream>

int main() {
  cudaFree(0);

  std::size_t shape[] = {100000000};
  Matrix v1 = init_matrix(shape, 1);
  Matrix v2 = init_matrix(shape, 1);
  Matrix sum = init_matrix(shape, 1);
  fill_matrix(v1);
  fill_matrix(v2);

  cudaMalloc(&v1.d_data, v1.size * sizeof(float));
  cudaMalloc(&v2.d_data, v2.size * sizeof(float));
  cudaMalloc(&sum.d_data, sum.size * sizeof(float));
  cudaMemcpy(v1.d_data, v1.data, v1.size * sizeof(float),
             cudaMemcpyHostToDevice);
  cudaMemcpy(v2.d_data, v2.data, v2.size * sizeof(float),
             cudaMemcpyHostToDevice);

  dim3 dimBlock(32);
  dim3 dimGrid((v1.shape[0] + 31) / 32);

  auto t0 = std::chrono::high_resolution_clock::now();
  cu_add_1d<<<dimGrid, dimBlock>>>(v1.d_data, v2.d_data, sum.d_data,
                                   v1.shape[0]);
  cudaError_t err = cudaDeviceSynchronize();
  auto t1 = std::chrono::high_resolution_clock::now();
  if (err != cudaSuccess) {
    std::cerr << "CUDA error: " << cudaGetErrorString(err) << std::endl;
    return 1;
  }

  cudaMemcpy(sum.data, sum.d_data, sum.size * sizeof(float),
             cudaMemcpyDeviceToHost);

  Matrix expected = init_matrix(shape, 1);
  addition_1d(v1, v2, expected);
  bool ok = verify(expected, sum);

  report(ok ? "cuda add_1d [OK]" : "cuda add_1d [FAIL]",
         std::chrono::duration<double, std::milli>(t1 - t0).count());

  cudaFree(v1.d_data);
  cudaFree(v2.d_data);
  cudaFree(sum.d_data);
  free_matrix(v1);
  free_matrix(v2);
  free_matrix(sum);
  free_matrix(expected);
  return ok ? 0 : 1;
}
