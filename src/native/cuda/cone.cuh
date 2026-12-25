#pragma once

#include <type_traits>

#include "core/components/cone.hpp"
#include "cuda/spaxels.cuh"
#include "kernels.hpp"

namespace gbkfit {

namespace cuda {

// The blocks of a kernel that a multiprocessor holds at once at the least
// (see SMDISK_MIN_BLOCKS): 2 of the float ones, which run 1.6 times faster
// than at the compiler's own choice of 1
template<typename T>
constexpr int SMCONE_MIN_BLOCKS = std::is_same_v<T, float> ? 2 : 1;

template<typename T, Output Out> __global__ void
__launch_bounds__(BLOCK_SIZE, SMCONE_MIN_BLOCKS<T>)
cone_kernel(
        GBKFIT_GRID_CONSTANT const ConeArgs<T> a,
        GBKFIT_GRID_CONSTANT const GridArgs<T> g,
        GBKFIT_GRID_CONSTANT const FieldsArgs<T> f)
{
    // Parallelization: per spaxel, a warp each (see warp_spaxel_evaluate)
    using Voxel = gbkfit::SmconeVoxel<Out, T>;
    warp_spaxel_evaluate(
            g.spat_size[2], g,
            [&](int x, int y, int z) { return Voxel(x, y, z, a, g, f); });
}

} // namespace cuda

template<typename T> void
kernels::cone_evaluate(
        const ConeArgs<T>& a, const GridArgs<T>& g, const FieldsArgs<T>& f)
{
    with_gmodel_output(g, f, [&]<Output Out>() {
        cuda::launch("cone", cuda::spaxel_threads(g, true),
                cuda::cone_kernel<T, Out>, a, g, f);
    });
}

} // namespace gbkfit

#define INSTANTIATE(T)\
    template void gbkfit::kernels::cone_evaluate(\
            const ConeArgs<T>&, const GridArgs<T>&, const FieldsArgs<T>&);
