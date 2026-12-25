#include "core/components/smooth_disk.hpp"
#include "host/parallel.hpp"
#include "kernels.hpp"

namespace gbkfit::kernels {

template<typename T> void
smooth_disk_evaluate(
        const DiskArgs<T>& a, const GridArgs<T>& g, const FieldsArgs<T>& f)
{
    const int size_z = gmodel_smdisk_size_z(a, g);
    with_disk_kernel(
            a, g, f, [&]<Output Out, bool Full, bool Search, bool Thick>() {
        host::for_each_spaxel(g, [&](int x, int y) {
            for (int z = 0; z < size_z; ++z) {
                gmodel_smdisk_evaluate_spaxel<Out, Full, Search, Thick>(
                        x, y, z, a, g, f, LightAdd<host::add<T>>{});
            }
        });
    });
}

template void smooth_disk_evaluate(
        const DiskArgs<float>&, const GridArgs<float>&,
        const FieldsArgs<float>&);
template void smooth_disk_evaluate(
        const DiskArgs<double>&, const GridArgs<double>&,
        const FieldsArgs<double>&);

} // namespace gbkfit::kernels
