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
