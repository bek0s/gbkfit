#pragma once

#include "core/components/bar.hpp"
#include "cuda/atomics.cuh"
#include "cuda/spaxels.cuh"
#include "kernels.hpp"

namespace gbkfit {

namespace cuda {

template<typename T, Output Out> __global__ void
bar_kernel(
        GBKFIT_GRID_CONSTANT const BarArgs<T> a,
        GBKFIT_GRID_CONSTANT const GridArgs<T> g,
        GBKFIT_GRID_CONSTANT const FieldsArgs<T> f)
{
    // Parallelization: per spaxel, a warp each (see warp_spaxel_evaluate)
    const auto evaluate = [&](int x, int y, int z, const auto& light) {
        gbkfit::gmodel_smbar_evaluate_voxel<Out>(x, y, z, a, g, f, light);
    };
    warp_spaxel_evaluate(
            g.spat_size[2], g, [&](int x, int y, int z) {
                return VoxelPoint<decltype(evaluate)>{evaluate, x, y, z};
            });
}

template<typename T> __global__ void
bar_projected_kernel(
        GBKFIT_GRID_CONSTANT const BarArgs<T> a,
        GBKFIT_GRID_CONSTANT const GridArgs<T> g)
{
    // Parallelization: per spaxel
    int x, y;
    if (!thread_pixel(g.spat_size[0], g.spat_size[1], x, y))
        return;
    gbkfit::gmodel_smbar_evaluate_pixel(x, y, a, g, LightAdd<add<T>>{});
}

template<typename T, Output Out> __global__ void
bar_layer_kernel(
        GBKFIT_GRID_CONSTANT const BarArgs<T> a,
        GBKFIT_GRID_CONSTANT const GridArgs<T> g,
        GBKFIT_GRID_CONSTANT const FieldsArgs<T> f)
{
    // Parallelization: per spaxel
    int x, y;
    if (!thread_pixel(g.spat_size[0], g.spat_size[1], x, y))
        return;
    gbkfit::gmodel_smbar_evaluate_layer<Out>(
            x, y, a, g, f, LightAdd<add<T>>{});
}

} // namespace cuda

template<typename T> void
kernels::bar_evaluate(
        const BarArgs<T>& a, const GridArgs<T>& g, const FieldsArgs<T>& f)
{
    if (!a.height)
    {
        with_gmodel_output(g, f, [&]<Output Out>() {
            cuda::launch("bar_layer", cuda::spaxel_threads(g, false),
                    cuda::bar_layer_kernel<T, Out>, a, g, f);
        });
        return;
    }
    if (a.projected)
    {
        cuda::launch("bar_projected", cuda::spaxel_threads(g, false),
                cuda::bar_projected_kernel<T>, a, g);
        return;
    }
    with_gmodel_output(g, f, [&]<Output Out>() {
        cuda::launch("bar", cuda::spaxel_threads(g, true),
                cuda::bar_kernel<T, Out>, a, g, f);
    });
}

} // namespace gbkfit

#define INSTANTIATE(T)\
    template void gbkfit::kernels::bar_evaluate(\
            const BarArgs<T>&, const GridArgs<T>&, const FieldsArgs<T>&);
