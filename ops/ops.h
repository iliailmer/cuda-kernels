#pragma once

#include <cstddef>

// housekeeping
typedef struct {
  float *data;        // host
  float *d_data;      // device
  std::size_t *shape; // dims
  std::size_t rank;   // number of dimensions
} Matrix;

Matrix init_matrix(std::size_t *shape, std::size_t rank);
void free_matrix(Matrix m);

// ops
void vector_addition(Matrix *v1, Matrix *v2, Matrix *sum);
void matrix_multiplication(Matrix *m1, Matrix *m2, Matrix *sum);
void rgb_2_gray(Matrix *rgb, Matrix *gray);
