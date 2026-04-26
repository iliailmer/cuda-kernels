#include "bench.h"
#include <cmath>
#include <cstddef>
#include <iostream>
#include <vector>

static void display_helper(const float *&data, std::size_t rank,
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
}

void report(const std::string &label, double ms) {
  std::cout << label << ": " << ms << " ms" << std::endl;
}

void fill_constant(Matrix &m, float value) {
  for (std::size_t i = 0; i < m.size; i++)
    m.data[i] = value;
}

bool verify(const Matrix &expected, const Matrix &actual, float eps) {
  if (expected.size != actual.size) {
    std::cerr << "verify: size mismatch (expected " << expected.size
              << ", actual " << actual.size << ")" << std::endl;
    return false;
  }
  std::size_t bad = 0;
  for (std::size_t i = 0; i < expected.size; i++) {
    if (std::fabs(expected.data[i] - actual.data[i]) > eps) {
      if (bad < 10) {
        std::cerr << "  [" << i << "] expected " << expected.data[i]
                  << ", got " << actual.data[i] << std::endl;
      }
      bad++;
    }
  }
  if (bad > 0) {
    std::cerr << "verify: " << bad << " / " << expected.size
              << " mismatches" << std::endl;
    return false;
  }
  return true;
}
