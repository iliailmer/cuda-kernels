#ifdef __CUDACC__
__global__ void cu_matmul_2d(const float *M1, const float *M2, float *Prod,
                             int rows_M1, int rows_M2, int cols_M2);
__global__ void cu_tiled_matmul_2d(const float *M1, const float *M2,
                                   float *Prod, int rows_M1, int cols_M1,
                                   int cols_M2);
__global__ void cu_add_2d(const float *M1, const float *M2, float *Sum,
                          int rows, int cols);
__global__ void cu_add_1d(const float *M1, const float *M2, float *Sum,
                          int shape);
#endif
