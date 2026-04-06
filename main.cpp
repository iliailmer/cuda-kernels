// NOTE: 2D Arrays mostly?
#include "kernels/kernels.h"
#include "ops/ops.h"
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <chrono>
#include <vector>

void display_helper(const float *&data, std::size_t rank,
                    const std::vector<size_t> &shape) {
  if (rank == 0) {
    std::cout << *data++;
    return;
  }
  const char *p_sep = "";
  std::cout << "{";
  for (std::size_t i = 0; i < shape[0]; i++) {
    std::cout << p_sep;
    display_helper(data, rank - 1,
                   std::vector<size_t>(shape.begin() + 1, shape.end()));
    p_sep = ", ";
  }
  std::cout << "}";
}
void display_matrix(Matrix m) {
  std::vector<size_t> shape(m.shape, m.shape + m.rank);
  const float *data = m.data;
  display_helper(data, m.rank, shape);
  std::cout << std::endl;
};

int main(int argc, char *argv[]) {
  bool use_cuda = argc > 1 && std::string(argv[1]) == "cuda";

  std::size_t rank = 2;
  std::size_t shape_1[] = {1000, 1000};
  std::size_t shape_2[] = {1000, 1000};
  Matrix m1 = init_matrix(shape_1, rank);
  Matrix m2 = init_matrix(shape_2, rank);
  fill_matrix(m1);
  fill_matrix(m2);

  auto start = std::chrono::high_resolution_clock::now();

  if (use_cuda) {
#ifdef __CUDACC__
    cudaFree(0); // warm up CUDA context

    Matrix prod = init_matrix(shape_1, rank);
    dim3 dimBlock(32, 32);
    dim3 dimGrid((m2.shape[1] + 31) / 32, (m1.shape[0] + 31) / 32);

    cudaMalloc(&m1.d_data, m1.size * sizeof(float));
    cudaMalloc(&m2.d_data, m2.size * sizeof(float));
    cudaMalloc(&prod.d_data, prod.size * sizeof(float));

    cudaMemcpy(m1.d_data, m1.data, m1.size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(m2.d_data, m2.data, m2.size * sizeof(float), cudaMemcpyHostToDevice);

    start = std::chrono::high_resolution_clock::now();
    cu_matmul_2d<<<dimGrid, dimBlock>>>(m1.d_data, m2.d_data, prod.d_data, m2.shape[0]);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
      std::cerr << "CUDA error: " << cudaGetErrorString(err) << std::endl;
      return 1;
    }
    auto end = std::chrono::high_resolution_clock::now();
    auto ms = std::chrono::duration<double, std::milli>(end - start).count();
    std::cout << "CUDA matmul: " << ms << " ms" << std::endl;

    cudaMemcpy(prod.data, prod.d_data, prod.size * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(m1.d_data); cudaFree(m2.d_data); cudaFree(prod.d_data);
    free_matrix(prod);
#endif
  } else {
    Matrix prod = matmul_2d(m1, m2);
    auto end = std::chrono::high_resolution_clock::now();
    auto ms = std::chrono::duration<double, std::milli>(end - start).count();
    std::cout << "CPU matmul: " << ms << " ms" << std::endl;
    free_matrix(prod);
  }

  free_matrix(m1);
  free_matrix(m2);
}
