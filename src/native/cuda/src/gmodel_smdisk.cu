#include "gbkfit/cuda/kernels_gmodel.hpp"
#include "launch.cuh"
#include "gbkfit/cuda/wrapper_gmodel.hpp"

namespace gbkfit::cuda {

template<typename T> void
GModelWrapper<T>::gmodel_smdisk_evaluate(
        const DiskArgs<T>& a, const GridArgs<T>& g, const FieldsArgs<T>& f)
{
    // (the voxels need not be in memory, so there can be more than an int
    // holds, e.g. 1300 x 1300 x 1300)
    const long long n = 1LL * g.spat_size[0] * g.spat_size[1]
            * gbkfit::gmodel_smdisk_size_z(a, g);
    with_disk_kernel(a, g, f, [&]<Output Out, bool Full, bool Search>() {
        launch("gmodel_smdisk_evaluate", n,
                kernels::gmodel_smdisk_evaluate<T, Out, Full, Search>,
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
