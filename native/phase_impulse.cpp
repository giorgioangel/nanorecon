// Horizontal impulse response of the 2025 HA phase worker at the strip center.
#include "paganin_filter.h"
#include <cmath>
#include <cstdio>

int main() {
    constexpr int width = 2528, height = 46, margin = 20;
    static float input[height][width]{}, output[height-2*margin][width]{};
    for (auto& row : input) row[width/2] = 1;
    PaganinParameters p{};
    p.paganin_marge = margin;
    p.paganin_l_micron = sqrtf((1.239842e-3f / 116) * 1.19198837e6f * 1000 * M_PI);
    p.image_pixel_size_y = p.image_pixel_size_x = 8.64f;
    p.unsharp_sigma = 1.2f;
    p.unsharp_coeff = 4;
    p.pag_version = 2;
    paganin_worker(&input[0][0], height, width, p, 0, 1, &output[0][0]);
    return std::fwrite(output[2], sizeof(float), width, stdout) != width;
}
