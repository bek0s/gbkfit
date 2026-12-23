#include "gbkfit/cuda/kernels_gmodel.hpp"
#include "launch.cuh"
#include "gbkfit/cuda/wrapper_gmodel.hpp"

namespace gbkfit::cuda {

template<typename T> void
GModelWrapper<T>::gmodel_smdisk_evaluate(
        const DiskArgs<T>& a, const GridArgs<T>& g, const FieldsArgs<T>& f)
{
    // (a warp per spaxel of a thick disk that is not loose or tilted, a
    // thread per spaxel of any other, see kernels::gmodel_smdisk_evaluate)
    const long long nspat = 1LL * g.spat_size[0] * g.spat_size[1];
    const bool thick = gbkfit::gmodel_smdisk_size_z(a, g) > 1;
    with_disk_kernel(a, g, f, [&]<Output Out, bool Full, bool Search>() {
        if constexpr (!Search) {
            if (thick) {
                launch("gmodel_smdisk_evaluate", kernels::WARP_SIZE * nspat,
                        kernels::gmodel_smdisk_evaluate<
                                T, Out, Full, Search, true>, a, g, f);
                return;
            }
        }
        launch("gmodel_smdisk_evaluate", nspat,
                kernels::gmodel_smdisk_evaluate<T, Out, Full, Search, false>,
                a, g, f);
    });
}

// (only this member here, see gmodel_mcdisk.cu)
#define INSTANTIATE(T)\
    template void GModelWrapper<T>::gmodel_smdisk_evaluate(\
            const DiskArgs<T>&, const GridArgs<T>&, const FieldsArgs<T>&);
INSTANTIATE(float)
INSTANTIATE(double)
#undef INSTANTIATE

} // namespace gbkfit::cuda
