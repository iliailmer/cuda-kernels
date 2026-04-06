#ifdef __CUDACC__
__global__ void cu_matmul_2d(const float *M1, const float *M2, float *Prod,
                             int shape);
__global__ void cu_add_2d(const float *M1, const float *M2, float *Sum,
                          int shape);
__global__ void cu_add_1d(const float *M1, const float *M2, float *Sum,
                          int shape);
#endif
