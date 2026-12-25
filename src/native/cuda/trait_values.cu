#include "core/components/trait_values.hpp"
#include "cuda/launch.cuh"
#include "kernels.hpp"

namespace gbkfit::cuda {

template<typename T> __global__ void
trait_values_kernel(DiskTraitsArgs<T> a)
{
    // Parallelization: per point
    const long long j = thread_item();
    if (j < a.npoints)
        gmodel_disk_traits_point(j, a);
}

} // namespace gbkfit::cuda

namespace gbkfit::kernels {

template<typename T> void
trait_values_evaluate(const DiskTraitsArgs<T>& a)
{
    cuda::launch("trait_values", a.npoints, cuda::trait_values_kernel<T>, a);
}

template void trait_values_evaluate(const DiskTraitsArgs<float>&);
template void trait_values_evaluate(const DiskTraitsArgs<double>&);

} // namespace gbkfit::kernels
