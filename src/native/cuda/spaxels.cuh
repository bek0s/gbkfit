#pragma once

// The spaxels of the kernels of the components: a thread each, or a warp
// each, a voxel for each of its threads, whose light it adds up

#include "core/components/light.hpp"
#include "core/indices.hpp"
#include "cuda/launch.cuh"

namespace gbkfit::cuda {

// The number of threads of the kernel of a component on the grid g: a warp
// for each spaxel, or one thread each
template<typename T> long long
spaxel_threads(const GridArgs<T>& g, bool warp)
{
    return (warp ? WARP_SIZE : 1LL) * g.spat_size[0] * g.spat_size[1];
}

// The spaxel (x, y) of the warp of the thread of a kernel of one warp per
// spaxel of size_x x size_y spaxels, if the warp has one, and the lane of
// the thread in the warp. (The blocks must hold whole warps: then every
// lane of a warp has the same answer.)
__device__ inline bool
warp_spaxel(int size_x, int size_y, int& x, int& y, int& lane)
{
    const long long tid = thread_item();
    const long long warp = tid / WARP_SIZE;
    lane = tid % WARP_SIZE;
    if (warp >= 1LL * size_x * size_y)
        return false;
    x = warp % size_x;
    y = warp / size_x;
    return true;
}

// The sum of value over the lanes of a warp, in lane 0: in pairs, in the
// same order on every run (a tree), unlike atomic adds. Every lane must
// call it.
template<typename T> __device__ inline T
warp_sum(T value)
{
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
        value += __shfl_down_sync(0xffffffffu, value, offset);
    return value;
}

// The least and the greatest value over the lanes of a warp, in every
// lane. Every lane must call them.
__device__ inline int
warp_min(int value)
{
    for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2)
        value = min(value, __shfl_xor_sync(0xffffffffu, value, mask));
    return value;
}

__device__ inline int
warp_max(int value)
{
    for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2)
        value = max(value, __shfl_xor_sync(0xffffffffu, value, mask));
    return value;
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

// What keeps the light of a point of a voxel (see LightAdd), for
// warp_light_add (a voxel of a loose or tilted disk can have the light of
// several rings: one at a time, see warp_spaxel_evaluate)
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
    // (none, e.g. off the disk: nothing to add)
    if (!__any_sync(0xffffffffu, v.set))
        return;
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
// warp_spaxel), a voxel per lane, a warp of voxels at a time, and add
// their light to the spaxel (see warp_light_add), a point of each voxel at
// a time. voxel(x, y, z) gives the evaluation of a voxel: its next(light)
// evaluates its next point, with light a LightKeep, and returns whether
// it may have more, and its finish() ends it (see gbkfit::SmdiskVoxel and
// gbkfit::SmconeVoxel, and VoxelPoint for a voxel of one point). The light
// of a spaxel is then added up in the same order on every run, unlike by
// atomic adds, and the voxels of a spaxel are still evaluated in parallel:
// one thread per spaxel would leave the GPU too few threads (and the slow
// voxels near the centre of a spheroid to a few of them).
template<typename T, typename VoxelT> __device__ void
warp_spaxel_evaluate(int size_z, const GridArgs<T>& g, VoxelT voxel)
{
    int x, y, lane;
    if (!warp_spaxel(g.spat_size[0], g.spat_size[1], x, y, lane))
        return;
    for (int z0 = 0; z0 < size_z; z0 += WARP_SIZE)
    {
        const int z = z0 + lane;
        auto evaluation = voxel(x, y, z);
        bool more = z < size_z;
        while (__any_sync(0xffffffffu, more))
        {
            VoxelLight<T> light;
            if (more)
                more = evaluation.next(LightKeep<T>{&light});
            warp_light_add(x, y, lane, light, g);
        }
        if (z < size_z)
            evaluation.finish();
    }
}

// The evaluation of a voxel (x, y, z) of one point, by evaluate(x, y, z,
// light) (see warp_spaxel_evaluate)
template<typename EvaluateT>
struct VoxelPoint
{
    const EvaluateT& evaluate;
    int x, y, z;

    template<typename LightT> __device__ bool
    next(const LightT& light) const
    {
        evaluate(x, y, z, light);
        return false;
    }

    __device__ void
    finish() const {}
};

} // namespace gbkfit::cuda
