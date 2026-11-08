#include "rmsnorm.h"
#include <cmath>
#include <limits>
#include <stdexcept>
namespace helix {
void rmsnorm(const float* input, const float* weight, float* output,
             std::size_t rows, std::size_t width, float epsilon) {
  if (!input || !weight || !output || width == 0 || !std::isfinite(epsilon) || epsilon <= 0 ||
      rows > std::numeric_limits<std::size_t>::max() / width)
    throw std::invalid_argument("invalid RMSNorm buffers, dimensions, or epsilon");
  for (std::size_t row = 0; row < rows; ++row) {
    double sum = 0;
    for (std::size_t j = 0; j < width; ++j) {
      const double value = input[row * width + j];
      sum += value * value;
    }
    const double scale = 1.0 / std::sqrt(sum / width + epsilon);
    for (std::size_t j = 0; j < width; ++j)
      output[row * width + j] = static_cast<float>(input[row * width + j] * scale * weight[j]);
  }
}
}
