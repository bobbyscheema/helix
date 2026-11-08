#include "rmsnorm.h"
#include <cmath>
#include <stdexcept>
int main() {
  float input[] = {1, 2, 3, 4, 0, 0, 0, 0};
  const float weight[] = {1, 2, 1, 2};
  float output[8] = {};
  helix::rmsnorm(input, weight, output, 2, 4, 1e-5f);
  for (int j = 0; j < 8; ++j) {
    const float expected = j < 4 ? input[j] * weight[j] / std::sqrt(7.5f + 1e-5f) : 0;
    if (std::abs(output[j] - expected) > 1e-6f) return 1;
  }
  helix::rmsnorm(input, weight, input, 2, 4, 1e-5f);
  for (int j = 0; j < 8; ++j)
    if (std::abs(input[j] - output[j]) > 1e-6f) return 2;
  try { helix::rmsnorm(input, weight, output, 1, 0, 1e-5f); }
  catch (const std::invalid_argument&) { return 0; }
  return 3;
}
