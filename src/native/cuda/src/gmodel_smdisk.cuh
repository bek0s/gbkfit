#pragma once

#include "gbkfit/cuda/kernels_gmodel.hpp"
#include "launch.cuh"

namespace gbkfit::cuda {

// Launch the kernel of a smooth disk (declared in gmodel_smdisk.cu, which
// picks it): a warp per spaxel of a thick disk, a thread per spaxel of a
// thin one, see kernels::gmodel_smdisk_evaluate
template<typename T, Output Out, bool Full, bool Search, bool Thick> void
gmodel_smdisk_launch(
        const DiskArgs<T>& a, const GridArgs<T>& g, const FieldsArgs<T>& f)
{
    const long long nspat = 1LL * g.spat_size[0] * g.spat_size[1];
    launch("gmodel_smdisk_evaluate",
            (Thick ? kernels::WARP_SIZE : 1) * nspat,
            kernels::gmodel_smdisk_evaluate<T, Out, Full, Search, Thick>,
            a, g, f);
}

#define INSTANTIATE(T, OUT, FULL, SEARCH, THICK)\
    template void gmodel_smdisk_launch<\
            T, Output::OUT, FULL, SEARCH, THICK>(\
            const DiskArgs<T>&, const GridArgs<T>&, const FieldsArgs<T>&);

} // namespace gbkfit::cuda
