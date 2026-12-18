#include "ops.h"
const float weight_r = 0.299;
const float weight_g = 0.587;
const float weight_b = 0.114;

Matrix img_rgb_2_gray(const Matrix img) {
  Matrix gray;
  gray = init_matrix(img.shape, img.rank);

  // naive approach
  for (auto channel_idx = 0; channel_idx < img.shape[img.rank - 1];
       channel_idx++) {
  }
  return gray;
}
