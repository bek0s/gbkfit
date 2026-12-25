#pragma once

#include "gbkfit/cuda/kernels_gmodel.hpp"
#include "launch.cuh"
#include "gbkfit/cuda/wrapper_gmodel.hpp"

namespace gbkfit::cuda {

template<typename T> void
GModelWrapper<T>::gmodel_smspheroid_evaluate(
        const SpheroidArgs<T>& a, const GridArgs<T>& g, const FieldsArgs<T>& f)
{
    // Of the projection, or on voxels
    if (a.projected) {
        launch("gmodel_smspheroid_evaluate_projected",
                g.spat_size[0] * g.spat_size[1],
                kernels::gmodel_smspheroid_evaluate_projected<T>, a, g);
        return;
    }
    // One warp per spaxel, see kernels::gmodel_smspheroid_evaluate
    const long long n = 1LL * kernels::WARP_SIZE * g.spat_size[0]
            * g.spat_size[1];
    with_gmodel_output(g, f, [&]<Output Out>() {
        launch("gmodel_smspheroid_evaluate", n,
                kernels::gmodel_smspheroid_evaluate<T, Out>, a, g, f);
    });
}

// Only this member here: the others are in files of their own
#define INSTANTIATE(T)\
    template void GModelWrapper<T>::gmodel_smspheroid_evaluate(\
            const SpheroidArgs<T>&, const GridArgs<T>&,\
            const FieldsArgs<T>&);

} // namespace gbkfit::cuda
