// The detector and grid samplers used in the original interpolation runs.
#if defined(NANORECON_LANCZOS3)
#include "lanczos_table.cuh"

static inline __device__ int lanczos_slot(float fraction) {
    return max(0, min(1024, __float2int_rn(fraction * 1024.f)));
}

static inline __device__ float lanczos(const float* row, int width, float x) {
    const int j = (int)floorf(x);
    const int slot = lanczos_slot(x - j);
    float value = 0.f;
    #pragma unroll
    for (int k = 0; k < 6; ++k)
        value += tab3[slot][k] * row[min(width - 1, max(0, j + k - 2))];
    return value;
}

static inline __device__ float interpolate_detector_row(const float* row, int width, float x) {
    if (x < 0.f || x > width - 1.f)
        return 0.f;
    return lanczos(row, width, x);
}

static inline __device__ float interpolate_grid(const float* data, int width, int height,
                                                   float x, float y) {
    const int i = (int)floorf(y);
    const int slot = lanczos_slot(y - i);
    float value = 0.f;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        const float* row = data + min(max(i + k - 2, 0), height - 1) * width;
        value += tab3[slot][k] * lanczos(row, width, x);
    }
    return value;
}
#else
static inline __device__ float cubic4(float a, float b, float c, float d, float t) {
    return b + 0.5f * t * ((c - a) + t * ((2*a - 5*b + 4*c - d) + t * (3*(b - c) + d - a)));
}

static inline __device__ float interpolate_detector_row(const float* row, int width, float x) {
    if (x < 0.f || x > width - 1.f)
        return 0.f;
    const int j = (int)floorf(x);
    const float t = x - j;
    const float a = row[max(j - 1, 0)];
    const float b = row[j];
    const float c = row[min(j + 1, width - 1)];
    const float d = row[min(j + 2, width - 1)];
    return cubic4(a, b, c, d, t);
}

static inline __device__ float interpolate_grid(const float* data, int width, int height,
                                                   float x, float y) {
    const int ix = (int)floorf(x), iy = (int)floorf(y);
    const float u = x - ix, v = y - iy;
    float z[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float* row = data + min(max(iy + k - 1, 0), height - 1) * width;
        z[k] = cubic4(row[min(max(ix - 1, 0), width - 1)],
                      row[min(max(ix,     0), width - 1)],
                      row[min(max(ix + 1, 0), width - 1)],
                      row[min(max(ix + 2, 0), width - 1)], u);
    }
    return cubic4(z[0], z[1], z[2], z[3], v);
}
#endif
