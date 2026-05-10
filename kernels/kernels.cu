// TODO: (cu_add_2d): add bounds check `if (ty < rows && tx < cols) ...` before
// write.

#include "kernels.h"
#define MATRIX_TILE_SIZE 32
__global__ void cu_matmul_2d(const float *M1, const float *M2, float *Prod,
                             int rows_M1, int cols_M1, int cols_M2) {
  int tx = blockIdx.x * blockDim.x + threadIdx.x; // col
  int ty = blockIdx.y * blockDim.y + threadIdx.y; // row

  float out = 0.0;

  if (ty < cols_M1 && tx < rows_M1) { // cols_M1 == rows_M2
    for (int k = 0; k < cols_M1; k++) {
      out += M1[ty * cols_M1 + k] * M2[k * cols_M1 + tx];
    }
    Prod[ty * cols_M1 + tx] = out;
  }
}

__global__ void cu_tiled_matmul_2d(const float *M1, const float *M2,
                                   float *Prod, int rows_M1, int cols_M1,
                                   int cols_M2) {
  __shared__ float m1_tile[MATRIX_TILE_SIZE][MATRIX_TILE_SIZE];
  __shared__ float m2_tile[MATRIX_TILE_SIZE][MATRIX_TILE_SIZE];
  int col = blockIdx.x * MATRIX_TILE_SIZE + threadIdx.x; // col
  int row = blockIdx.y * MATRIX_TILE_SIZE + threadIdx.y; // row

  float out = 0.0;

  for (int i = 0; i < (cols_M1 / MATRIX_TILE_SIZE); i++) {
    m1_tile[threadIdx.y][threadIdx.x] =
        M1[row * cols_M1 + (i * MATRIX_TILE_SIZE + threadIdx.x)];
    m2_tile[threadIdx.y][threadIdx.x] =
        M2[(i * MATRIX_TILE_SIZE + threadIdx.y) * cols_M2 + col];
    __syncthreads();

    for (int k = 0; k < MATRIX_TILE_SIZE; k++) {
      out += m1_tile[threadIdx.y][k] * m2_tile[k][threadIdx.x];
    }
    __syncthreads();
  }
  Prod[row * rows_M1 + col] = out;
}

__global__ void cu_add_1d(const float *M1, const float *M2, float *sum,
                          int shape) {
  int tx = blockIdx.x * blockDim.x + threadIdx.x; // col

  if (tx < shape)
    sum[tx] = M1[tx] + M2[tx];
}

__global__ void cu_add_2d(const float *M1, const float *M2, float *Prod,
                          int rows, int cols) {
  int tx = blockIdx.x * blockDim.x + threadIdx.x; // col
  int ty = blockIdx.y * blockDim.y + threadIdx.y; // row

  if (tx < cols && ty < rows)
    Prod[ty * cols + tx] = M1[ty * cols + tx] + M2[ty * cols + tx];
}
