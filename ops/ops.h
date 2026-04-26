#pragma once

#include <cstddef>

// housekeeping
typedef struct {
  float *data;   // host
  float *d_data; // device
  std::size_t size;
  std::size_t *shape; // dims
  std::size_t rank;   // number of dimensions
  std::size_t *strides;
} Matrix;

Matrix init_matrix(std::size_t *shape, std::size_t rank);
void fill_matrix(Matrix &M);
void free_matrix(Matrix m);

// ops
float dot_product(const Matrix &v1, const Matrix &v2);
void addition_1d(const Matrix &m1, const Matrix &m2, Matrix &sum);
Matrix addition_2d(const Matrix &m1, const Matrix &m2);
Matrix matmul_2d(const Matrix &m1, const Matrix &m2);
Matrix rgb_2_gray(const Matrix &rgb);
