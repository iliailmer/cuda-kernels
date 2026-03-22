#include "ops/ops.h"
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <vector>

void display_helper(const float *&data, std::size_t rank,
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
};

int main(int argc, char *argv[]) {
  std::size_t rank = 2;
  std::size_t shape_1[] = {3, 2};
  std::size_t shape_2[] = {2, 3};
  Matrix m1 = init_matrix(shape_1, rank);
  Matrix m2 = init_matrix(shape_2, rank);
  display_matrix(m1);

  free_matrix(m1);
  free_matrix(m2);
}
