#include "core/components/cloud_disk.hpp"
#include "host/parallel.hpp"
#include "kernels.hpp"

namespace gbkfit::kernels {

// Evaluate the clouds of a disk with the kernel of their deposit (Linear,
// see MCDiskArgs::linear)
template<bool Linear, typename T> static void
evaluate_clouds(
        const DiskArgs<T>& a, const GridArgs<T>& g, const MCDiskArgs<T>& mc,
        const FieldsArgs<T>& f)
{
    // Parallelization: per cloud (each has its own stream of random
    // numbers; see gmodel_mcdisk_evaluate_cloud)
    #pragma omp parallel for
    for (int ci = 0; ci < mc.nclouds; ++ci)
        gmodel_mcdisk_evaluate_cloud<host::atomic_add_word, Linear>(
                ci, a, g, mc, f);
}

template<typename T> void
cloud_disk_evaluate(
        const DiskArgs<T>& a, const GridArgs<T>& g, const MCDiskArgs<T>& mc,
        const FieldsArgs<T>& f)
{
    if (mc.linear)
        evaluate_clouds<true>(a, g, mc, f);
    else
        evaluate_clouds<false>(a, g, mc, f);

    // Their sums into the outputs, and the fields of each voxel from the
    // moments of its clouds (see CloudSums)
    gmodel_mcdisk_outputs(mc.sums, g, [](const FixedPlane<T>& p, T* out) {
        host::fixed_merge(p, out);
    });
    if (f.fields)
    {
        const long long nspat = 1LL * g.spat_size[0] * g.spat_size[1]
                * g.spat_size[2];
        #pragma omp parallel for
        for (long long idx = 0; idx < nspat; ++idx)
            gmodel_mcdisk_fields_moments(idx, a, g, f, mc.sums.fields);
    }
    if (mc.sums.bad)
        mc.sums.bad[0] = 0;
}

template void cloud_disk_evaluate(
        const DiskArgs<float>&, const GridArgs<float>&,
        const MCDiskArgs<float>&, const FieldsArgs<float>&);
template void cloud_disk_evaluate(
        const DiskArgs<double>&, const GridArgs<double>&,
        const MCDiskArgs<double>&, const FieldsArgs<double>&);

} // namespace gbkfit::kernels
