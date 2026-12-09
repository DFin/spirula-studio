#include "app/MaskRectify.h"
#include <algorithm>
#include <cmath>
#include <utility>

namespace app {
namespace {

using Vec = std::array<double, 3>;
constexpr double kPi = 3.14159265358979323846;

double dot(const Vec& a, const Vec& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

Vec cross(const Vec& a, const Vec& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]};
}

Vec unit(Vec v) {
    const double norm = std::sqrt(dot(v, v));
    for (double& value : v) value /= norm;
    return v;
}

}  // namespace

bool MaskRectify::plan(const camhost::Camera& camera, double x, double y,
                       double fov_deg, double roll_deg, int size) {
    if (camera.width <= 0 || camera.height <= 0 || size <= 0 ||
        !(x >= 0 && x < camera.width && y >= 0 && y < camera.height) ||
        !(fov_deg > 0 && fov_deg < 150) || !std::isfinite(roll_deg))
        return false;
    const double center[2] = {x, y};
    Vec forward;
    if (!camhost::pixel_ray(camera, center, forward.data())) return false;
    forward = unit(forward);
    const Vec reference = std::abs(forward[1]) < 0.999 ? Vec{0, 1, 0} : Vec{0, 0, -1};
    const Vec right = unit(cross(reference, forward));
    const Vec down = cross(forward, right);
    const double roll = roll_deg * kPi / 180;
    Vec ax, ay;
    for (int i = 0; i < 3; ++i) {
        ax[i] = std::cos(roll) * right[i] + std::sin(roll) * down[i];
        ay[i] = -std::sin(roll) * right[i] + std::cos(roll) * down[i];
    }

    width_ = camera.width;
    height_ = camera.height;
    size_ = size;
    const double half = size / 2.0;
    const double focal = half / std::tan(fov_deg * kPi / 360);
    source_pixels_.assign((size_t)size * size, {-1, -1});
    bool visible = false;
    for (int row = 0; row < size; ++row) {
        for (int col = 0; col < size; ++col) {
            double ray[3], px[2];
            const double u = (col + 0.5 - half) / focal;
            const double v = (row + 0.5 - half) / focal;
            for (int i = 0; i < 3; ++i) ray[i] = forward[i] + u * ax[i] + v * ay[i];
            if (!camhost::ray_in_frame(camera, ray, px)) continue;
            source_pixels_[(size_t)row * size + col] = {(float)px[0], (float)px[1]};
            visible = true;
        }
    }
    if (!visible) return false;

    // Gather in the original raster so a magnified view leaves no holes.
    view_indices_.assign((size_t)width_ * height_, -1);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int row = 0; row < height_; ++row) {
        for (int col = 0; col < width_; ++col) {
            const double px[2] = {col + 0.5, row + 0.5};
            Vec ray;
            if (!camhost::pixel_ray(camera, px, ray.data())) continue;
            const double z = dot(ray, forward);
            if (z <= 0) continue;
            const double u = half + focal * dot(ray, ax) / z;
            const double v = half + focal * dot(ray, ay) / z;
            if (!(u >= 0 && u < size && v >= 0 && v < size)) continue;
            const int32_t at = (int)v * size + (int)u;
            if (source_pixels_[(size_t)at][0] >= 0)
                view_indices_[(size_t)row * width_ + col] = at;
        }
    }
    return true;
}

bool MaskRectify::sample(const nn::Image& source, nn::Image& view) const {
    if (source.width != width_ || source.height != height_ || source.channels != 3 ||
        source_pixels_.empty())
        return false;
    view = {size_, size_, 3, std::vector<uint8_t>(source_pixels_.size() * 3, 128)};
    for (size_t i = 0; i < source_pixels_.size(); ++i) {
        const auto& px = source_pixels_[i];
        if (px[0] < 0) continue;
        const float u = std::clamp(px[0] - 0.5f, 0.0f, (float)(width_ - 1));
        const float v = std::clamp(px[1] - 0.5f, 0.0f, (float)(height_ - 1));
        const int x0 = (int)u, y0 = (int)v;
        const int x1 = std::min(x0 + 1, width_ - 1), y1 = std::min(y0 + 1, height_ - 1);
        const float dx = u - x0, dy = v - y0;
        for (int c = 0; c < 3; ++c) {
            const auto p = [&](int x, int y) { return source.data[((size_t)y * width_ + x) * 3 + c]; };
            const float top = p(x0, y0) * (1 - dx) + p(x1, y0) * dx;
            const float bottom = p(x0, y1) * (1 - dx) + p(x1, y1) * dx;
            view.data[i * 3 + c] = (uint8_t)std::lround(top * (1 - dy) + bottom * dy);
        }
    }
    return true;
}

bool MaskRectify::restore(sam::Mask& mask, uint8_t outside) const {
    if (mask.data.empty()) return true;
    if (mask.width != size_ || mask.height != size_ || mask.data.size() != source_pixels_.size())
        return false;
    std::vector<uint8_t> data(view_indices_.size(), outside);
    for (size_t i = 0; i < data.size(); ++i) {
        const int32_t at = view_indices_[i];
        if (at >= 0) data[i] = mask.data[(size_t)at];
    }
    mask.width = width_;
    mask.height = height_;
    mask.data = std::move(data);
    return true;
}

}  // namespace app
