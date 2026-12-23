#pragma once

#include <gbkfit/gmodel/gmodels.hpp>
#include <gbkfit/gmodel/transfer.hpp>

#include "gbkfit/cuda/kernels_common.hpp"

namespace gbkfit::cuda::kernels {

template<typename T, bool Linear> __global__ void
gmodel_mcdisk_evaluate(
        GBKFIT_GRID_CONSTANT const DiskArgs<T> a,
        GBKFIT_GRID_CONSTANT const GridArgs<T> g,
        GBKFIT_GRID_CONSTANT const MCDiskArgs<T> mc,
        GBKFIT_GRID_CONSTANT const FieldsArgs<T> f)
{
    // Parallelization: per cloud
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= mc.nclouds)
        return;

    // (each cloud has its own stream of random numbers; see
    // gmodel_mcdisk_evaluate_cloud)
    gbkfit::gmodel_mcdisk_evaluate_cloud<
            atomic_add_word<unsigned long long>, Linear>(
            tid, a, g, mc, f);
}

template<typename T> __global__ void
gmodel_mcdisk_merge(FixedPlane<T> p, T* out)
{
    // Parallelization: per sum
    const long long tid = 1LL * blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= p.size)
        return;

    gbkfit::gmodel_mcdisk_merge(tid, p, out);
}

template<typename T> __global__ void
gmodel_mcdisk_fields_moments(
        DiskArgs<T> a, GridArgs<T> g, FieldsArgs<T> f, FixedPlane<T> sums)
{
    // Parallelization: per voxel
    const long long nthreads = 1LL * g.spat_size[0] * g.spat_size[1]
            * g.spat_size[2];
    const long long tid = 1LL * blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nthreads)
        return;

    gbkfit::gmodel_mcdisk_fields_moments(tid, a, g, f, sums);
}

// The light of a voxel of a smooth component, kept by LightKeep (see
// LightAdd), if it has any (set)
template<typename T>
struct VoxelLight
{
    bool set = false;
    T rvalue = 0, orvalue = 0, vvalue = 0, dvalue = 0;
    bool dimmed = false;
    VoxelOpacity<T> opacity;
};

// What keeps the light of a voxel (see LightAdd), for warp_light_add: of
// one point per voxel (a voxel of a loose or tilted disk can have the
// light of several rings)
template<typename T>
struct LightKeep
{
    VoxelLight<T>* out;

    constexpr void
    operator()(
            int, int, T rvalue, T orvalue, T vvalue, T dvalue,
            const VoxelOpacity<T>* o, const GridArgs<T>& g) const
    {
        out->set = true;
        out->rvalue = rvalue;
        out->orvalue = orvalue;
        out->vvalue = vvalue;
        out->dvalue = dvalue;
        out->dimmed = o != nullptr;
        if (!o)
            return;
        for (int k = 0; k < g.nopacity; ++k)
        {
            out->opacity.front[k] = o->front[k];
            out->opacity.own[k] = o->own[k];
        }
    }
};

// Add the light of the voxels of the lanes of a warp (see LightKeep), all
// of the spaxel (x, y), to the pixel and the spectrum of the spaxel of
// the outputs of g (those it has; see gmodel_light_write): lane 0 adds
// their sum (see warp_sum) in each channel of their lines. Every lane
// must call it.
template<typename T> __device__ void
warp_light_add(
        int x, int y, int lane, const VoxelLight<T>& v, const GridArgs<T>& g)
{
    if (g.image)
    {
        const T sum = warp_sum(v.set ? v.orvalue * g.image_scale : T{0});
        if (lane == 0)
            g.image[index_2d_to_1d(x, y, g.spat_size[0])] += sum;
    }
    if (!g.scube)
        return;
    for (int l = 0; l < g.nlines; ++l)
    {
        // The channels of the line of each lane, and those of any lane
        T flux = 0, centre = 0, sigma = 0;
        int cmin = 0, cmax = -1;
        bool on = false;
        if (v.set)
        {
            gbkfit::gmodel_spectrum_line(
                    l, v.rvalue, v.vvalue, v.dvalue,
                    v.dimmed ? &v.opacity : nullptr, g,
                    flux, centre, sigma);
            on = gbkfit::gmodel_line_range(
                    centre, sigma, 0, g.spec_size, g.spec_step, g.spec_zero,
                    cmin, cmax);
        }
        const int lo = warp_min(on ? cmin : g.spec_size);
        const int hi = warp_max(on ? cmax : -1);
        LineChannels<T> line;
        if (on)
        {
            line = LineChannels<T>(
                    flux, centre, sigma, cmin, g.spec_step, g.spec_zero);
        }
        for (int c = lo; c <= hi; ++c)
        {
            const T sum = warp_sum(
                    on && c >= cmin && c <= cmax ? line.next() : T{0});
            if (lane == 0)
            {
                g.scube[index_3d_to_1d(
                        x, y, c, g.spat_size[0], g.spat_size[1])] += sum;
            }
        }
    }
}

// Evaluate the size_z voxels of the spaxel of the warp of the thread (see
// warp_spaxel) by evaluate(x, y, z, light), a voxel per lane, a warp of
// voxels at a time, with light a LightKeep, and add their light to the
// spaxel (see warp_light_add). The light of a spaxel is then added up in
// the same order on every run, unlike by atomic adds, and the voxels of
// a spaxel are still evaluated in parallel: one thread per spaxel would
// leave the GPU too few threads (and the slow voxels near the centre of a
// spheroid to a few of them).
template<typename T, typename EvaluateT> __device__ void
warp_spaxel_evaluate(int size_z, const GridArgs<T>& g, EvaluateT evaluate)
{
    int x, y, lane;
    if (!warp_spaxel(g.spat_size[0], g.spat_size[1], x, y, lane))
        return;
    for (int z0 = 0; z0 < size_z; z0 += WARP_SIZE)
    {
        const int z = z0 + lane;
        VoxelLight<T> light;
        if (z < size_z)
            evaluate(x, y, z, LightKeep<T>{&light});
        warp_light_add(x, y, lane, light, g);
    }
}

template<typename T, Output Out, bool FullKinematics, bool RingSearch,
         bool PerWarp>
__global__ void
gmodel_smdisk_evaluate(
        GBKFIT_GRID_CONSTANT const DiskArgs<T> a,
        GBKFIT_GRID_CONSTANT const GridArgs<T> g,
        GBKFIT_GRID_CONSTANT const FieldsArgs<T> f)
{
    // Parallelization: per spaxel. A thick disk that is not loose or
    // tilted takes a warp per spaxel (see warp_spaxel_evaluate). Any
    // other takes a thread per spaxel, which evaluates the voxels of its
    // spaxel in turn (as on the host) and adds their light to the
    // spaxel in the same order on every run: a voxel of a loose or
    // tilted disk can be in several rings, each with its own light, and
    // a thin disk is evaluated once per spaxel.
    const int size_z = gbkfit::gmodel_smdisk_size_z(a, g);
    const auto evaluate = [&](int x, int y, int z, const auto& light) {
        gbkfit::gmodel_smdisk_evaluate_spaxel<Out, FullKinematics, RingSearch>(
                x, y, z, a, g, f, light);
    };
    if constexpr (PerWarp) {
        warp_spaxel_evaluate(size_z, g, evaluate);
        return;
    }
    int x, y, z;
    if (!thread_voxel(g.spat_size[0], g.spat_size[1], 1, x, y, z))
        return;
    for (z = 0; z < size_z; ++z)
        evaluate(x, y, z, LightAdd<add<T>>{});
}

template<typename T, Output Out> __global__ void
gmodel_smcone_evaluate(
        GBKFIT_GRID_CONSTANT const ConeArgs<T> a,
        GBKFIT_GRID_CONSTANT const GridArgs<T> g,
        GBKFIT_GRID_CONSTANT const FieldsArgs<T> f)
{
    // Parallelization: per spaxel, a warp each (see warp_spaxel_evaluate)
    warp_spaxel_evaluate(
            g.spat_size[2], g, [&](int x, int y, int z, const auto& light) {
                gbkfit::gmodel_smcone_evaluate_voxel<Out>(
                        x, y, z, a, g, f, light);
            });
}

template<typename T, Output Out> __global__ void
gmodel_smspheroid_evaluate(
        GBKFIT_GRID_CONSTANT const SpheroidArgs<T> a,
        GBKFIT_GRID_CONSTANT const GridArgs<T> g,
        GBKFIT_GRID_CONSTANT const FieldsArgs<T> f)
{
    // Parallelization: per spaxel, a warp each (see warp_spaxel_evaluate)
    warp_spaxel_evaluate(
            g.spat_size[2], g, [&](int x, int y, int z, const auto& light) {
                gbkfit::gmodel_smspheroid_evaluate_voxel<Out>(
                        x, y, z, a, g, f, light);
            });
}

template<typename T> __global__ void
gmodel_smspheroid_evaluate_projected(
        GBKFIT_GRID_CONSTANT const SpheroidArgs<T> a,
        GBKFIT_GRID_CONSTANT const GridArgs<T> g)
{
    // Parallelization: per 2d spatial position
    const int nthreads = g.spat_size[0] * g.spat_size[1];
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nthreads)
        return;

    int x, y;
    index_1d_to_2d(x, y, tid, g.spat_size[0]);

    gbkfit::gmodel_smspheroid_evaluate_pixel(
            x, y, a, g, LightAdd<add<T>>{});
}

template<typename T> __global__ void
gmodel_opacity_accumulate(int size_x, int size_y, int size_z, T* opacity)
{
    // Parallelization: per 2d spatial position (the threads of a warp read
    // adjacent values)
    const int nthreads = size_x * size_y;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nthreads)
        return;

    int x, y;
    index_1d_to_2d(x, y, tid, size_x);

    gbkfit::gmodel_opacity_accumulate(x, y, size_x, size_y, size_z, opacity);
}

// The most channels that a thread of the march marches (see
// gmodel_transfer_march): whole channels of the output, of all their
// sub-channels (see TransferArgs::subchannels)
constexpr int TRANSFER_CHUNK = 64;
static_assert(TRANSFER_CHUNK >= TRANSFER_SUBCHANNEL_NUM_MAX);

// The number of channels of the march of a thread
template<typename T> constexpr int
transfer_chunk_size(const TransferArgs<T>& a)
{
    return TRANSFER_CHUNK / a.subchannels * a.subchannels;
}

// The number of chunks of channels of the march of a spectral axis
template<typename T> constexpr int
transfer_chunks(const TransferArgs<T>& a)
{
    const int size = transfer_chunk_size(a);
    return (a.spec_size + size - 1) / size;
}

template<typename T, bool HasLineOpacity> __global__ void
gmodel_transfer_march(TransferArgs<T> a)
{
    // Parallelization: per 2d spatial position and chunk of channels.
    // Each thread reads the fields of each voxel once, and adds their light
    // to the channels of its chunk that their lines reach. The threads of
    // a warp are adjacent spaxels of one chunk: they read adjacent fields,
    // which the warps of the other chunks then read from the cache.
    const int nchunks = transfer_chunks(a);
    const long long nthreads = 1LL * a.spat_size[0] * a.spat_size[1]
            * nchunks;
    const long long tid = 1LL * blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nthreads)
        return;

    const int x = tid % a.spat_size[0];
    const int chunk = tid / a.spat_size[0] % nchunks;
    const int y = tid / (1LL * a.spat_size[0] * nchunks);
    const int c0 = chunk * transfer_chunk_size(a);
    const int c1 = std::min(c0 + transfer_chunk_size(a), a.spec_size);

    // (the optical depth of the lines in front and of the voxel, with
    // line opacity)
    constexpr int nline = HasLineOpacity ? TRANSFER_CHUNK : 1;
    T light[TRANSFER_CHUNK] = {};
    T tau[nline];
    T dk[nline] = {};
    gbkfit::gmodel_transfer_march<HasLineOpacity>(
            x, y, c0, c1, a, light, tau, dk);
    gbkfit::gmodel_transfer_add_light(x, y, c0, c1, a, light);
}

template<typename T> __global__ void
gmodel_transfer_opacity_front(TransferArgs<T> a)
{
    // Parallelization: per 2d spatial position
    const int nthreads = a.spat_size[0] * a.spat_size[1];
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nthreads)
        return;

    const int x = tid % a.spat_size[0];
    const int y = tid / a.spat_size[0];
    gbkfit::gmodel_transfer_opacity_front(x, y, a);
}

template<typename T> __global__ void
gmodel_transfer_transmission(
        int nx, int ny, int nrows, int nopacity,
        const T* opacity_front, const T* ratios, const T* tau, T* out)
{
    // Parallelization: per 3d position in out
    const long long nthreads = 1LL * nx * ny * nrows;
    const long long tid = 1LL * blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nthreads)
        return;

    const int x = int(tid % nx);
    const int y = int(tid / nx % ny);
    const int r = int(tid / (1LL * nx * ny));
    gbkfit::gmodel_transfer_transmission(
            x, y, r, nx, ny, nopacity, opacity_front, ratios, tau, out);
}

template<typename T> __global__ void
gmodel_disk_traits_evaluate(DiskTraitsArgs<T> a)
{
    // Parallelization: per point
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= a.npoints)
        return;

    gbkfit::gmodel_disk_traits_point(tid, a);
}

} // namespace gbkfit::cuda::kernels
