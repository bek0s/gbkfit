#include "core/components/trait_values.hpp"
#include "kernels.hpp"

namespace gbkfit::kernels {

template<typename T> void
trait_values_evaluate(const DiskTraitsArgs<T>& a)
{
    #pragma omp parallel for
    for (int j = 0; j < a.npoints; ++j)
        gmodel_disk_traits_point(j, a);
}

template void trait_values_evaluate(const DiskTraitsArgs<float>&);
template void trait_values_evaluate(const DiskTraitsArgs<double>&);

} // namespace gbkfit::kernels
