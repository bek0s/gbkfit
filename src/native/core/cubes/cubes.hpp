#pragma once

// Operations on cubes

#include "core/indices.hpp"

namespace gbkfit {

template<typename T> constexpr void
dmodel_dcube_downscale(
        int x, int y, int z,
        int scale_x, int scale_y, int scale_z,
        int offset_x, int offset_y, int offset_z,
        int src_size_x, int src_size_y, int src_size_z,
        int dst_size_x, int dst_size_y, int dst_size_z,
        const T* src_dcube, T* dst_dcube)
{
    const T nfactor = T{1} / (scale_x * scale_y * scale_z);

    // Src cube 3d index
    int nx = offset_x + x * scale_x;
    int ny = offset_y + y * scale_y;
    int nz = offset_z + z * scale_z;

    // Calculate average value under the current position
    T sum = 0;
    for(int dsz = 0; dsz < scale_z; ++dsz)
    {
    for(int dsy = 0; dsy < scale_y; ++dsy)
    {
    for(int dsx = 0; dsx < scale_x; ++dsx)
    {
        int idx = index_3d_to_1d(
                nx + dsx,
                ny + dsy,
                nz + dsz,
                src_size_x, src_size_y);

        sum += src_dcube[idx];
    }
    }
    }

    // Dst cube 1d index
    int idx = index_3d_to_1d(x, y, z, dst_size_x, dst_size_y);

    dst_dcube[idx] = sum * nfactor;
}

// The voxel (x, y, z) of the convolution of the spectra of src along z
// with a kernel for each channel (e.g. an LSF that varies with
// wavelength), into dst: the light of the channel zs of src goes to the
// channels zs + k - nk / 2, with the weights kernels[zs * nk + k] (k <
// nk). Light from beyond the cube is 0.
template<typename T> constexpr void
dmodel_dcube_convolve_z(
        int x, int y, int z,
        int size_x, int size_y, int size_z,
        int nk, const T* kernels, const T* src, T* dst)
{
    const int half = nk / 2;
    T sum = 0;
    for (int k = 0; k < nk; ++k)
    {
        // The channel of src whose light reaches z with the weight k
        const int zs = z - k + half;
        if (zs < 0 || zs >= size_z)
            continue;
        sum += kernels[zs * nk + k]
                * src[index_3d_to_1d(x, y, zs, size_x, size_y)];
    }
    dst[index_3d_to_1d(x, y, z, size_x, size_y)] = sum;
}

// The row (y, z) of dmodel_dcube_convolve_z, summed weight by weight over
// the contiguous pixels of the rows of src (for the host, where this is
// much faster than voxel by voxel)
template<typename T> constexpr void
dmodel_dcube_convolve_z_row(
        int y, int z,
        int size_x, int size_y, int size_z,
        int nk, const T* kernels, const T* src, T* dst)
{
    const int half = nk / 2;
    T* out = dst + index_3d_to_1d(0, y, z, size_x, size_y);
    for (int x = 0; x < size_x; ++x)
        out[x] = 0;
    for (int k = 0; k < nk; ++k)
    {
        const int zs = z - k + half;
        if (zs < 0 || zs >= size_z)
            continue;
        const T w = kernels[zs * nk + k];
        if (w == 0)
            continue;
        const T* in = src + index_3d_to_1d(0, y, zs, size_x, size_y);
        for (int x = 0; x < size_x; ++x)
            out[x] += w * in[x];
    }
}

// The weighted sum of the pixels of region r in channel z of a cube with
// npix pixels in each channel, into out[z][r] (out has nregions values
// in each channel). The region has the pixels indices[k] of the channel,
// with the weights weights[k], for k from indptr[r] to indptr[r + 1] - 1.
template<typename T> constexpr void
dmodel_regions_sum(
        int r, int z,
        int nregions, int npix,
        const int* indptr, const int* indices, const T* weights,
        const T* cube, T* out)
{
    // Accumulate in double precision: a region can have many pixels
    const T* channel = cube + static_cast<long long>(z) * npix;
    double sum = 0;
    for (int k = indptr[r]; k < indptr[r + 1]; ++k)
    {
        sum += static_cast<double>(weights[k]) * channel[indices[k]];
    }
    out[z * nregions + r] = static_cast<T>(sum);
}

} // namespace gbkfit
