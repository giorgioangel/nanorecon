// Cropped filtered backprojection and its transpose for the HA geometry.
#include <cmath>
#include <cuda_runtime.h>

#include "roi_fbp_source.cuh"

namespace {

constexpr int crop_size = 256;
constexpr int grid_size = 4635;
constexpr int center = (grid_size - 1) / 2;
constexpr int angles_count = 6500;
constexpr int bins = 2528;
constexpr float scale = 1.0 / 0.000864;
// The upstream kernel launches four pixels per thread in 16×16-thread blocks.
constexpr int quadrant = 16 * ((grid_size + 31) / 32);

__device__ bool inside_circle(int x, int y) {
    const int dx = x - center, dy = y - center;
    return dx * dx + dy * dy <= center * center;
}

__device__ float relative(int pixel, float axis) {
    return roi_relative_coordinate(pixel, axis - center, axis, quadrant);
}

__device__ float bin_position(float xr, float yr, float2 direction, float axis) {
    return roi_detector_coordinate(direction.x, direction.y, xr, yr, axis);
}

template<bool HigherOrder>
__global__ void backproject(
    const float* sino, float* crops, const float2* directions, const int2* origins, float axis
) {
    constexpr int tile = 256;
    __shared__ float2 angles[tile];
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    const int2 origin = origins[blockIdx.z];
    const int x = origin.x + ix, y = origin.y + iy;
    const bool inside = inside_circle(x, y);
    const float xr = relative(x, axis), yr = relative(y, axis);
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    float sum = 0.f;

    for (int first = 0; first < angles_count; first += tile) {
        const int count = min(tile, angles_count - first);
        if (tid < count)
            angles[tid] = directions[first + tid];
        __syncthreads();
        if (inside) {
            for (int i = 0; i < count; ++i) {
                const float h = bin_position(xr, yr, angles[i], axis);
                if (h >= 0.f && h <= bins - 1.f) {
                    const float* row = sino + (first + i) * bins;
                    if constexpr (HigherOrder)
                        sum += cubic_interpolation(row, bins, h, 0);
                    else
                        sum += linear_interpolation(row, bins, h, 0);
                }
            }
        }
        __syncthreads();
    }
    crops[(blockIdx.z * crop_size + iy) * crop_size + ix] = sum * scale;
}

template<bool HigherOrder>
__device__ void splat(float* sums, int first, float h, float value) {
    const int bin = __float2int_rd(h);
    const float t = h - bin;
    const int next = min(bin + 1, bins - 1);
    if constexpr (HigherOrder) {
#if defined(NANORECON_LANCZOS3)
        const int slot = lanczos_slot(t);
        #pragma unroll
        for (int k = 0; k < 6; ++k)
            atomicAdd(sums + (min(bins-1, max(0, bin+k-2)) - first), tab3[slot][k] * value);
#else
        const float u = 1.f - t;
        // Apply the four coefficients of the upstream cubic4 polynomial.
        atomicAdd(sums + (max(0, bin - 1) - first), (-.5f * t * u * u) * value);
        atomicAdd(sums + (bin - first), (1.f + .5f * t * t * (3.f * t - 5.f)) * value);
        atomicAdd(sums + (next - first), (.5f * t * (1.f + t * (4.f - 3.f * t))) * value);
        atomicAdd(sums + (min(bin + 2, bins - 1) - first), (-.5f * t * t * u) * value);
#endif
    } else {
        atomicAdd(sums + (bin - first), (1.f - t) * value);
        atomicAdd(sums + (next - first), t * value);
    }
}

template<bool HigherOrder>
__global__ void backproject_adjoint(
    const float* crops, float* sino, const float2* directions, const int2* origins, float axis
) {
    constexpr int n_threads = 256;
    constexpr int copies = 4;
    // At most sqrt(2)*128 bins from the crop center, plus interpolation support.
    constexpr int half_width = 186;
    constexpr int histogram_size = 2 * half_width + 1;
    __shared__ float sums[copies][histogram_size];
    const int view = blockIdx.x;
    const unsigned int crop = blockIdx.y;
    const int2 origin = origins[crop];
    const float2 angle = directions[view];
    const float midpoint = bin_position(
        relative(origin.x + crop_size / 2, axis), relative(origin.y + crop_size / 2, axis),
        angle, axis
    );
    if (midpoint < -half_width || midpoint > bins - 1 + half_width)
        return;
    const int first = __float2int_rd(midpoint) - half_width;
    const int tid = threadIdx.x;
    for (int copy = 0; copy < copies; ++copy) {
        for (int bin = tid; bin < histogram_size; bin += n_threads)
            sums[copy][bin] = 0.f;
    }
    __syncthreads();

    float* local = sums[(tid / warpSize) % copies];
    const float* image = crops + crop * crop_size * crop_size;
    const int x = origin.x + tid;
    const float xr = relative(x, axis);
    for (int iy = 0; iy < crop_size; ++iy) {
        const int y = origin.y + iy;
        if (!inside_circle(x, y))
            continue;
        const float h = bin_position(xr, relative(y, axis), angle, axis);
        if (h >= 0.f && h <= bins - 1.f) {
            const float value = image[iy * crop_size + tid];
            splat<HigherOrder>(local, first, h, value);
        }
    }
    __syncthreads();

    float* row = sino + view * bins;
    for (int j = tid; j < histogram_size; j += n_threads) {
        const int bin = first + j;
        if (bin >= 0 && bin < bins) {
            float sum = 0.f;
            for (int copy = 0; copy < copies; ++copy)
                sum += sums[copy][j];
            if (sum != 0.f)
                atomicAdd(row + bin, sum * scale);
        }
    }
}

}  // namespace

extern "C" void roi_angle_components(const float* angles, float2* directions, int count) {
    for (int i = 0; i < count; ++i)
        directions[i] = {std::cos(angles[i]), -std::sin(angles[i])};
}

extern "C" int roi_backproject(
    const float* sino, float* crops, const float2* directions, const int2* origins,
    int n_crops, float axis, int higher_order, cudaStream_t stream
) {
    const dim3 block(32, 8);
    const dim3 grid(crop_size / block.x, crop_size / block.y, n_crops);
    if (higher_order)
        backproject<true><<<grid, block, 0, stream>>>(sino, crops, directions, origins, axis);
    else
        backproject<false><<<grid, block, 0, stream>>>(sino, crops, directions, origins, axis);
    return cudaGetLastError();
}

extern "C" int roi_backproject_adjoint(
    const float* crops, float* sino, const float2* directions, const int2* origins,
    int n_crops, float axis, int higher_order, cudaStream_t stream
) {
    const dim3 grid(angles_count, n_crops);
    if (higher_order)
        backproject_adjoint<true><<<grid, 256, 0, stream>>>(crops, sino, directions, origins, axis);
    else
        backproject_adjoint<false><<<grid, 256, 0, stream>>>(crops, sino, directions, origins, axis);
    return cudaGetLastError();
}
