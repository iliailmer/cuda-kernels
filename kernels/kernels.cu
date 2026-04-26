#include "kernels.h"
__global__ void cu_matmul_2d(const float *M1, const float *M2, float *Prod,
                             int shape) {
  int tx = threadIdx.x; // col
  int ty = threadIdx.y; // row

  float out = 0.0;

  for (int k = 0; k < shape; k++) {
    out += M1[ty * shape + k] * M2[k * shape + tx];
  }
  Prod[ty * shape + tx] = out;
}

__global__ void cu_add_1d(const float *M1, const float *M2, float *sum,
                          int shape) {
  int tx = threadIdx.x; // col

  float out = 0.0;

  sum[tx] = M1[tx] + M2[tx];
}

__global__ void cu_add_2d(const float *M1, const float *M2, float *Prod,
                          int shape) {
  int tx = threadIdx.x; // col
  int ty = threadIdx.y; // row

  float out = 0.0;

  Prod[ty * shape + tx] = M1[ty * shape + tx] + M2[ty * shape + tx];
}
