#pragma once

namespace gbkfit {

// The arguments of the kernels of cubes. Plain data, so that they can be
// passed by value to a cuda kernel. The sizes are along x, y and z.

// The mean of blocks of scale voxels of src, from the voxel offset on,
// into dst
template<typename T>
struct DownscaleArgs
{
    int scale[3] = {1, 1, 1};
    int offset[3] = {0, 0, 0};
    int src_size[3] = {0, 0, 0};
    int dst_size[3] = {0, 0, 0};
    const T* src = nullptr;
    T* dst = nullptr;
};

// The convolution of the spectra of src along z with a kernel for each
// channel (e.g. an LSF that varies with wavelength), into dst: the light
// of the channel zs of src goes to the channels zs + k - nk / 2, with the
// weights kernels[zs * nk + k] (k < nk). Light from beyond the cube is 0.
template<typename T>
struct ConvolveArgs
{
    int size[3] = {0, 0, 0};
    int nk = 0;
    const T* kernels = nullptr;
    const T* src = nullptr;
    T* dst = nullptr;
};

// The weighted sums of the pixels of nregions regions in each channel of a
// cube of size_z channels of npix pixels, into out[z][r]. The region r has
// the pixels indices[k] of the channel, with the weights weights[k], for k
// from indptr[r] to indptr[r + 1] - 1.
template<typename T>
struct RegionsArgs
{
    int nregions = 0;
    int npix = 0;
    int size_z = 0;
    const int* indptr = nullptr;
    const int* indices = nullptr;
    const T* weights = nullptr;
    const T* cube = nullptr;
    T* out = nullptr;
};

// The pixels of dst that take the means of the points of a finer src over
// them (size[0] x size[1] pixels from the pixel corner, in size[2]
// channels), added to what the pixels have without src (before, of those
// pixels alone). The points of src are on columns and rows that need not be
// as far apart everywhere: x_weights has the weight of each of its columns
// in the mean of each pixel along x, of shape (size[0], src_size[0]), and
// y_weights the same of its rows. A pixel takes as much of its mean as its
// share, from 0 to 1, and keeps as much less of what it has.
template<typename T>
struct MeansArgs
{
    int size[3] = {0, 0, 0};
    int corner[2] = {0, 0};
    int src_size[2] = {0, 0};
    int dst_size[2] = {0, 0};
    const T* x_weights = nullptr;
    const T* y_weights = nullptr;
    const T* share = nullptr;
    const T* src = nullptr;
    const T* before = nullptr;
    T* dst = nullptr;
};

} // namespace gbkfit
