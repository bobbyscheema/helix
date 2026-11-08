#pragma once
#include <cstddef>
namespace helix {
// Contiguous row-major FP32 reference. Buffers must contain rows * width floats.
// Input/output may alias exactly; weight must not overlap output.
void rmsnorm(const float* input, const float* weight, float* output,
             std::size_t rows, std::size_t width, float epsilon);
}
