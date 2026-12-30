#pragma once

#include "core/components/spheroid.hpp"
#include "cuda/atomics.cuh"
#include "cuda/spaxels.cuh"
#include "kernels.hpp"

namespace gbkfit {

namespace cuda {

template<typename T, Output Out, bool Turned> __global__ void
spheroid_kernel(
        GBKFIT_GRID_CONSTANT const SpheroidArgs<T> a,
        GBKFIT_GRID_CONSTANT const GridArgs<T> g,
        GBKFIT_GRID_CONSTANT const FieldsArgs<T> f)
{
    // Parallelization: per spaxel, a warp each (see warp_spaxel_evaluate)
    const auto evaluate = [&](int x, int y, int z, const auto& light) {
        gbkfit::gmodel_smspheroid_evaluate_voxel<Out, Turned>(
                x, y, z, a, g, f, light);
    };
    warp_spaxel_evaluate(
            g.spat_size[2], g, [&](int x, int y, int z) {
                return VoxelPoint<decltype(evaluate)>{evaluate, x, y, z};
            });
}

template<typename T> __global__ void
spheroid_projected_kernel(
        GBKFIT_GRID_CONSTANT const SpheroidArgs<T> a,
        GBKFIT_GRID_CONSTANT const GridArgs<T> g)
{
    // Parallelization: per spaxel
    int x, y;
    if (!thread_pixel(g.spat_size[0], g.spat_size[1], x, y))
        return;
    gbkfit::gmodel_smspheroid_evaluate_pixel(
            x, y, a, g, LightAdd<add<T>>{});
}

} // namespace cuda

template<typename T> void
kernels::spheroid_evaluate(
        const SpheroidArgs<T>& a, const GridArgs<T>& g,
        const FieldsArgs<T>& f)
{
    if (a.projected)
    {
        cuda::launch("spheroid_projected", cuda::spaxel_threads(g, false),
                cuda::spheroid_projected_kernel<T>, a, g);
        return;
    }
    with_gmodel_output(g, f, [&]<Output Out>() {
    with_flag(a.theta0 != nullptr, [&]<bool Turned>() {
        cuda::launch("spheroid", cuda::spaxel_threads(g, true),
                cuda::spheroid_kernel<T, Out, Turned>, a, g, f);
    });
    });
}

} // namespace gbkfit

#define INSTANTIATE(T)\
    template void gbkfit::kernels::spheroid_evaluate(\
            const SpheroidArgs<T>&, const GridArgs<T>&, const FieldsArgs<T>&);
