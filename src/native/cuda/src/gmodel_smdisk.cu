#include <gbkfit/gmodel/gmodels.hpp>

#include "gbkfit/cuda/wrapper_gmodel.hpp"

namespace gbkfit::cuda {

// Launch the kernel of a smooth disk of these template arguments (see
// with_disk_kernel). Only declared here: the kernels take long to compile,
// so each is in a file of its own (see gmodel_smdisk.cuh).
template<typename T, Output Out, bool Full, bool Search, bool Thick> void
gmodel_smdisk_launch(
        const DiskArgs<T>& a, const GridArgs<T>& g, const FieldsArgs<T>& f);

template<typename T> void
GModelWrapper<T>::gmodel_smdisk_evaluate(
        const DiskArgs<T>& a, const GridArgs<T>& g, const FieldsArgs<T>& f)
{
    with_disk_kernel(
            a, g, f, [&]<Output Out, bool Full, bool Search, bool Thick>() {
        gmodel_smdisk_launch<T, Out, Full, Search, Thick>(a, g, f);
    });
}

// Only this member here: the others are in files of their own
#define INSTANTIATE(T)\
    template void GModelWrapper<T>::gmodel_smdisk_evaluate(\
            const DiskArgs<T>&, const GridArgs<T>&, const FieldsArgs<T>&);
INSTANTIATE(float)
INSTANTIATE(double)
#undef INSTANTIATE

} // namespace gbkfit::cuda
