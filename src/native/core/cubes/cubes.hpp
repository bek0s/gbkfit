#pragma once

// Operations on cubes

#include "core/cubes/args.hpp"
#include "core/indices.hpp"

namespace gbkfit {

// The voxel (x, y, z) of dst (see DownscaleArgs)
template<typename T> constexpr void
cube_downscale(int x, int y, int z, const DownscaleArgs<T>& a)
{
    const int x0 = a.offset[0] + x * a.scale[0];
    const int y0 = a.offset[1] + y * a.scale[1];
    const int z0 = a.offset[2] + z * a.scale[2];
    T sum = 0;
    for (int dz = 0; dz < a.scale[2]; ++dz) {
    for (int dy = 0; dy < a.scale[1]; ++dy) {
    for (int dx = 0; dx < a.scale[0]; ++dx) {
        sum += a.src[index_3d_to_1d(
                x0 + dx, y0 + dy, z0 + dz, a.src_size[0], a.src_size[1])];
    }
    }
    }
    const T nfactor = T{1} / (a.scale[0] * a.scale[1] * a.scale[2]);
    a.dst[index_3d_to_1d(x, y, z, a.dst_size[0], a.dst_size[1])]
            = sum * nfactor;
}

// The voxel (x, y, z) of dst (see ConvolveArgs)
template<typename T> constexpr void
cube_convolve_z(int x, int y, int z, const ConvolveArgs<T>& a)
{
    const int half = a.nk / 2;
    T sum = 0;
    for (int k = 0; k < a.nk; ++k)
    {
        // The channel of src whose light reaches z with the weight k
        const int zs = z - k + half;
        if (zs < 0 || zs >= a.size[2])
            continue;
        sum += a.kernels[zs * a.nk + k]
                * a.src[index_3d_to_1d(x, y, zs, a.size[0], a.size[1])];
    }
    a.dst[index_3d_to_1d(x, y, z, a.size[0], a.size[1])] = sum;
}

// The row (y, z) of cube_convolve_z, summed weight by weight over the
// contiguous pixels of the rows of src (for the host, where this is much
// faster than voxel by voxel)
template<typename T> constexpr void
cube_convolve_z_row(int y, int z, const ConvolveArgs<T>& a)
{
    const int half = a.nk / 2;
    const int size_x = a.size[0];
    T* out = a.dst + index_3d_to_1d(0, y, z, size_x, a.size[1]);
    for (int x = 0; x < size_x; ++x)
        out[x] = 0;
    for (int k = 0; k < a.nk; ++k)
    {
        const int zs = z - k + half;
        if (zs < 0 || zs >= a.size[2])
            continue;
        const T w = a.kernels[zs * a.nk + k];
        if (w == 0)
            continue;
        const T* in = a.src + index_3d_to_1d(0, y, zs, size_x, a.size[1]);
        for (int x = 0; x < size_x; ++x)
            out[x] += w * in[x];
    }
}

// The pixel (x, y) of those of dst in the channel z (see MeansArgs)
template<typename T> constexpr void
cube_means(int x, int y, int z, const MeansArgs<T>& a)
{
    const int pixel = index_2d_to_1d(x, y, a.size[0]);
    const T* x_weights = a.x_weights + x * a.src_size[0];
    const T* y_weights = a.y_weights + y * a.src_size[1];
    T sum = a.before[index_3d_to_1d(x, y, z, a.size[0], a.size[1])];
    for (int j = 0; j < a.src_size[1]; ++j)
    {
        // (most rows are of other pixels)
        if (y_weights[j] == 0)
            continue;
        const T* row = a.src
                + index_3d_to_1d(0, j, z, a.src_size[0], a.src_size[1]);
        T row_sum = 0;
        for (int i = 0; i < a.src_size[0]; ++i)
            row_sum += x_weights[i] * row[i];
        sum += y_weights[j] * row_sum;
    }
    T& value = a.dst[index_3d_to_1d(
            a.corner[0] + x, a.corner[1] + y, z, a.dst_size[0],
            a.dst_size[1])];
    value = (1 - a.share[pixel]) * value + a.share[pixel] * sum;
}

// The sum of the region r in the channel z (see RegionsArgs)
template<typename T> constexpr void
cube_regions_sum(int r, int z, const RegionsArgs<T>& a)
{
    // Accumulate in double precision: a region can have many pixels
    const T* channel = a.cube + static_cast<long long>(z) * a.npix;
    double sum = 0;
    for (int k = a.indptr[r]; k < a.indptr[r + 1]; ++k)
        sum += static_cast<double>(a.weights[k]) * channel[a.indices[k]];
    a.out[z * a.nregions + r] = static_cast<T>(sum);
}

} // namespace gbkfit
