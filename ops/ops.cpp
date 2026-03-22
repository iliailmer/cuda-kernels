// TODO: needs indexing helpers
#include "ops.h"
#include <cstddef>
#include <cstdlib>
#include <cstring>

Matrix init_matrix(std::size_t *shape, std::size_t rank) {
  Matrix m;
  m.rank = rank;
  m.shape = (std::size_t *)malloc(rank * sizeof(std::size_t));
  std::size_t size = 1;
  for (std::size_t i = 0; i < rank; i++) {
    m.shape[i] = shape[i];
    size *= shape[i];
  }
  m.data = (float *)malloc(size * sizeof(float));
  m.d_data = nullptr;
  return m;
}

void free_matrix(Matrix m) {
  free(m.shape);
  free(m.data);
}

void vector_addition(Matrix *v1, Matrix *v2, Matrix *sum) {
  for
}

void matrix_multiplication(Matrix *m1, Matrix *m2, Matrix *sum) {}
