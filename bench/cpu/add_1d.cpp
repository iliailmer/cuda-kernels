#include "../../ops/ops.h"
#include "../bench.h"
#include <chrono>
#include <cstddef>

int main() {
  std::size_t shape[] = {100000000};
  Matrix v1 = init_matrix(shape, 1);
  Matrix v2 = init_matrix(shape, 1);
  Matrix sum = init_matrix(shape, 1);
  fill_matrix(v1);
  fill_matrix(v2);

  auto t0 = std::chrono::high_resolution_clock::now();
  addition_1d(v1, v2, sum);
  auto t1 = std::chrono::high_resolution_clock::now();

  report("cpu add_1d",
         std::chrono::duration<double, std::milli>(t1 - t0).count());

  free_matrix(sum);
  free_matrix(v1);
  free_matrix(v2);
}
