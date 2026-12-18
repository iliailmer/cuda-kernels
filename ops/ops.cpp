#include "ops.h"
#include <cassert>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>

std::random_device rd;
std::mt19937 gen(rd());
std::uniform_int_distribution<int> dist(0, 10);

Matrix init_matrix(std::size_t *shape, std::size_t rank) {
  Matrix m;
  m.rank = rank;
  m.shape = (std::size_t *)malloc(rank * sizeof(std::size_t));
  m.strides = (std::size_t *)malloc(rank * sizeof(std::size_t));
  std::size_t size = 1;
  for (std::size_t i = 0; i < rank; i++) {
    m.shape[i] = shape[i];
    size *= shape[i];
  }
  m.size = size;
  m.strides[rank - 1] = 1;
  for (int i = rank - 2; i >= 0; i--) {
    m.strides[i] = m.strides[i + 1] * m.shape[i + 1];
  }
  m.data = (float *)malloc(size * sizeof(float));
  m.d_data = nullptr;
  return m;
}

auto get_index(const Matrix &M, size_t *idx) {
  std::size_t index = 0;
  for (int i = (int)M.rank - 1; i >= 0; i--) {
    index += idx[i] * M.strides[i];
  }

  return index;
}

void fill_matrix(Matrix &M) {
  auto size = M.size;

  std::size_t idx[M.rank];
  for (auto i = 0; i < (int)M.rank; i++) {
    idx[i] = 0;
  }
  while (size > 0) {
    auto index = get_index(M, idx);
    M.data[index] = (float)dist(gen);
    for (int d = (int)M.rank - 1; d >= 0; d--) {
      idx[d]++;
      if (idx[d] < M.shape[d])
        break;
      idx[d] = 0;
    }
    size--;
  }
}

void free_matrix(Matrix m) {
  free(m.shape);
  free(m.data);
  free(m.strides);
}

// OPERATIONS

void addition_1d(const Matrix &M1, const Matrix &M2, Matrix &sum) {
  assert(M1.size == M2.size && "in vector_addition, must have same size");
  assert(M1.rank == M2.rank && "in vector_addition, must have same rank");
  for (int i = 0; i < M1.rank; i++) {
    assert(M1.shape[i] == M2.shape[i] &&
           "in vector_addition, must have same shapes");
  }
  int rank = (int)M1.rank;
  auto size = M1.size;

  std::size_t idx[rank];
  for (auto i = 0; i < rank; i++) {
    idx[i] = 0;
  }
  while (size > 0) {
    auto index = get_index(M1, idx);
    sum.data[index] = M1.data[index] + M2.data[index];

    for (int d = rank - 1; d >= 0; d--) {
      idx[d]++;
      if (idx[d] < M1.shape[d])
        break;
      idx[d] = 0;
    }
    size--;
  }
}

Matrix addition_2d(const Matrix &M1, const Matrix &M2) {
  assert(M1.size == M2.size && "in addition_2d, must have same size");
  assert(M1.rank == M2.rank && "in addition_2d, must have same rank");
  assert(M1.rank == 2 && "in addition_2d, must have same rank");
  for (int i = 0; i < M1.rank; i++) {
    assert(M1.shape[i] == M2.shape[i] &&
           "in addition_2d, must have same shapes");
  }
  Matrix sum = init_matrix(M1.shape, M1.rank);
  for (int i = 0; i < (int)sum.shape[0]; i++) {
    for (int j = 0; j < (int)sum.shape[1]; j++) {
      sum.data[i * sum.strides[0] + j] =
          M1.data[i * M1.strides[0] + j] + M2.data[i * M2.strides[0] + j];
    }
  }
  return sum;
}

Matrix addition_3d(const Matrix &M1, const Matrix &M2) {
  // TODO: needed for img.cpp: to build CPU's RGB2GRAY
  assert(M1.size == M2.size && "in addition_2d, must have same size");
  assert(M1.rank == M2.rank && "in addition_2d, must have same rank");
  assert(M1.rank == 3 && "in addition_2d, must have same rank");
  for (int i = 0; i < M1.rank; i++) {
    assert(M1.shape[i] == M2.shape[i] &&
           "in addition_2d, must have same shapes");
  }
  Matrix sum = init_matrix(M1.shape, M1.rank);
  for (int i = 0; i < (int)sum.shape[0]; i++) {
    for (int j = 0; j < (int)sum.shape[1]; j++) {
      sum.data[i * sum.strides[0] + j] =
          M1.data[i * M1.strides[0] + j] + M2.data[i * M2.strides[0] + j];
    }
  }
  return sum;
}

Matrix matmul_2d(const Matrix &M1, const Matrix &M2) {
  // NOTE: naive version
  assert(M1.rank == M2.rank && "in matmul_2d, must have same rank");
  assert(M1.rank == 2 && "in matmul_2d, must have same rank");
  assert(M1.shape[1] == M2.shape[0] && "in matmul_2d, must have same shapes");
  std::size_t shape[2] = {M1.shape[0], M2.shape[1]};
  Matrix prod = init_matrix(shape, M1.rank);

  for (int i = 0; i < M1.shape[0]; i++) {
    for (int j = 0; j < M2.shape[1]; j++) {
      int ij = i * prod.strides[0] + j;
      for (int k = 0; k < M1.shape[1]; k++) {
        int ik = i * M1.strides[0] + k;
        int kj = k * M2.strides[0] + j;
        prod.data[ij] += M1.data[ik] * M2.data[kj];
      }
    }
  }

  return prod;
}
