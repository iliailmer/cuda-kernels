#include "../../ops/ops.h"
#include "../bench.h"
#include <chrono>
#include <cstddef>

int main() {
  std::size_t shape[] = {10000, 10000};
  Matrix m1 = init_matrix(shape, 2);
  Matrix m2 = init_matrix(shape, 2);
  fill_matrix(m1);
  fill_matrix(m2);

  auto t0 = std::chrono::high_resolution_clock::now();
  Matrix sum = addition_2d(m1, m2);
  auto t1 = std::chrono::high_resolution_clock::now();

  report("cpu add_2d",
         std::chrono::duration<double, std::milli>(t1 - t0).count());

  free_matrix(sum);
  free_matrix(m1);
  free_matrix(m2);
}
