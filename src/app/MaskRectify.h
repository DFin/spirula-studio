#pragma once

#include "data/CameraMath.h"
#include "nn/io/Image.h"
#include "sam/Sam.h"

#include <array>
#include <cstdint>
#include <vector>

namespace app {

// One camera-local pinhole view, with both pixel maps cached for the capture.
class MaskRectify {
public:
    bool plan(const camhost::Camera& camera, double x, double y, double fov_deg,
              double roll_deg, int size);
    bool sample(const nn::Image& source, nn::Image& view) const;
    bool restore(sam::Mask& mask, uint8_t outside) const;

private:
    int width_ = 0, height_ = 0, size_ = 0;
    std::vector<std::array<float, 2>> source_pixels_;
    std::vector<int32_t> view_indices_;
};

}  // namespace app
