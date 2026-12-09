#include "app/MaskRectify.h"
#include "core/CameraModel.h"

#include <algorithm>
#include <cstdio>

namespace {

bool check(bool good, const char* message) {
    if (!good) std::fprintf(stderr, "%s\n", message);
    return good;
}

bool test_camera(CameraModelType model, bool rotated) {
    camhost::Camera cam;
    cam.model = (int)model;
    cam.width = 181; cam.height = 161;
    cam.fx = 75; cam.fy = 75; cam.cx = 90.5; cam.cy = 80.5;
    app::MaskRectify rect;
    if (!check(rect.plan(cam, 90.5, 80.5, 57, rotated ? 180 : 0, 81), "plan failed")) return false;
    nn::Image source{cam.width, cam.height, 3, std::vector<uint8_t>(181 * 161 * 3)};
    for (int y = 0; y < cam.height; ++y)
        for (int x = 0; x < cam.width; ++x)
            source.data[((size_t)y * cam.width + x) * 3] = (uint8_t)x;
    nn::Image crop;
    if (!check(rect.sample(source, crop), "source sampling failed")) return false;
    if (!check(crop.width == 81 && crop.height == 81 && crop.data[(40 * 81 + 40) * 3] == 90,
               "crop center shifted")) return false;
    const uint8_t left = crop.data[(40 * 81 + 25) * 3];
    if (!check(rotated ? left > 90 : left < 90, "roll points in the wrong direction")) return false;

    sam::Mask cut;
    cut.width = cut.height = 81;
    cut.data.assign(81 * 81, 255);
    for (int y = 36; y <= 44; ++y)
        std::fill_n(cut.data.begin() + y * 81 + 35, 7, uint8_t{0});
    if (!check(rect.restore(cut, 255), "mask restore failed")) return false;
    return check(cut.width == cam.width && cut.height == cam.height, "mask is not in the stored raster") &&
           check(cut.data[80 * cam.width + 90] == 0, "source center was lost") &&
           check(cut.data[0] == 255, "the crop changed an uncovered pixel") &&
           check(!rect.restore(cut, 255), "accepted a mask with invalid dimensions");
}

}  // namespace

int main() {
    app::MaskRectify rect;
    return test_camera(CameraModelType::PINHOLE, false) &&
           test_camera(CameraModelType::FISHEYE, true) &&
           check(!rect.plan({}, 0, 0, 200, 0, 0), "accepted an invalid crop") ? 0 : 1;
}
