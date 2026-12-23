#include "gbkfit/cuda/kernels_gmodel.hpp"
#include "launch.cuh"
#include "gbkfit/cuda/wrapper_gmodel.hpp"

namespace gbkfit::cuda {

template<typename T> void
GModelWrapper<T>::gmodel_mcdisk_evaluate(
        const DiskArgs<T>& a, const GridArgs<T>& g, const MCDiskArgs<T>& mc,
        const FieldsArgs<T>& f)
{
    // (the kernel of the deposit of the clouds, see MCDiskArgs::linear)
    if (mc.linear)
        launch("gmodel_mcdisk_evaluate", mc.nclouds,
                kernels::gmodel_mcdisk_evaluate<T, true>, a, g, mc, f);
    else
        launch("gmodel_mcdisk_evaluate", mc.nclouds,
                kernels::gmodel_mcdisk_evaluate<T, false>, a, g, mc, f);
    // Their sums into the outputs, and the fields of each voxel from the
    // moments of its clouds (see CloudSums)
    gbkfit::gmodel_mcdisk_outputs(
            mc.sums, g, [](const FixedPlane<T>& p, T* out) {
                launch("gmodel_mcdisk_merge", p.size,
                        kernels::gmodel_mcdisk_merge<T>, p, out);
            });
    if (f.fields) {
        const long long n = 1LL * g.spat_size[0] * g.spat_size[1]
                * g.spat_size[2];
        launch("gmodel_mcdisk_fields_moments", n,
                kernels::gmodel_mcdisk_fields_moments<T>, a, g, f,
                mc.sums.fields);
    }
    if (mc.sums.bad) {
        check(cudaMemset(mc.sums.bad, 0, sizeof(int)),
              "gmodel_mcdisk_evaluate");
    }
}

// (only this member here: the disk kernels compile in files of their own,
// at once)
#define INSTANTIATE(T)\
    template void GModelWrapper<T>::gmodel_mcdisk_evaluate(\
            const DiskArgs<T>&, const GridArgs<T>&, const MCDiskArgs<T>&,\
            const FieldsArgs<T>&);
INSTANTIATE(float)
INSTANTIATE(double)
#undef INSTANTIATE

} // namespace gbkfit::cuda
