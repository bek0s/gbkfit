#include "core/components/smooth_disk.hpp"
#include "kernels.hpp"

namespace gbkfit {

namespace cuda {

// Launch the kernel of a smooth disk of these template arguments (see
// with_disk_kernel). Only declared here: the kernels take long to compile,
// so each is in a file of its own (see smooth_disk.cuh).
template<typename T, Output Out, bool FullKinematics, bool RingSearch,
         bool Thick> void
smooth_disk_launch(
        const DiskArgs<T>& a, const GridArgs<T>& g, const FieldsArgs<T>& f);

} // namespace cuda

template<typename T> void
kernels::smooth_disk_evaluate(
        const DiskArgs<T>& a, const GridArgs<T>& g, const FieldsArgs<T>& f)
{
    with_disk_kernel(
            a, g, f, [&]<Output Out, bool Full, bool Search, bool Thick>() {
        cuda::smooth_disk_launch<T, Out, Full, Search, Thick>(a, g, f);
    });
}

template void kernels::smooth_disk_evaluate(
        const DiskArgs<float>&, const GridArgs<float>&,
        const FieldsArgs<float>&);
template void kernels::smooth_disk_evaluate(
        const DiskArgs<double>&, const GridArgs<double>&,
        const FieldsArgs<double>&);

} // namespace gbkfit
