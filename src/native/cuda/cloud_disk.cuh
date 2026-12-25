#pragma once

#include "core/components/cloud_disk.hpp"
#include "cuda/atomics.cuh"
#include "cuda/launch.cuh"
#include "kernels.hpp"

namespace gbkfit {

namespace cuda {

template<typename T, bool Linear> __global__ void
cloud_disk_kernel(
        GBKFIT_GRID_CONSTANT const DiskArgs<T> a,
        GBKFIT_GRID_CONSTANT const GridArgs<T> g,
        GBKFIT_GRID_CONSTANT const MCDiskArgs<T> mc,
        GBKFIT_GRID_CONSTANT const FieldsArgs<T> f)
{
    // Parallelization: per cloud (each has its own stream of random
    // numbers; see gmodel_mcdisk_evaluate_cloud)
    const long long ci = thread_item();
    if (ci >= mc.nclouds)
        return;

    gbkfit::gmodel_mcdisk_evaluate_cloud<
            atomic_add_word<unsigned long long>, Linear>(
            ci, a, g, mc, f);
}

template<typename T> __global__ void
cloud_disk_fields_kernel(
        DiskArgs<T> a, GridArgs<T> g, FieldsArgs<T> f, FixedPlane<T> sums)
{
    // Parallelization: per voxel
    const long long nthreads = 1LL * g.spat_size[0] * g.spat_size[1]
            * g.spat_size[2];
    const long long tid = thread_item();
    if (tid >= nthreads)
        return;

    gbkfit::gmodel_mcdisk_fields_moments(tid, a, g, f, sums);
}

} // namespace cuda

template<typename T> void
kernels::cloud_disk_evaluate(
        const DiskArgs<T>& a, const GridArgs<T>& g, const MCDiskArgs<T>& mc,
        const FieldsArgs<T>& f)
{
    // The kernel of the deposit of the clouds, see MCDiskArgs::linear
    if (mc.linear)
        cuda::launch("cloud_disk", mc.nclouds,
                cuda::cloud_disk_kernel<T, true>, a, g, mc, f);
    else
        cuda::launch("cloud_disk", mc.nclouds,
                cuda::cloud_disk_kernel<T, false>, a, g, mc, f);
    // Their sums into the outputs, and the fields of each voxel from the
    // moments of its clouds (see CloudSums)
    gmodel_mcdisk_outputs(mc.sums, g, [](const FixedPlane<T>& p, T* out) {
        cuda::fixed_merge(p, out);
    });
    if (f.fields)
    {
        const long long n = 1LL * g.spat_size[0] * g.spat_size[1]
                * g.spat_size[2];
        cuda::launch("cloud_disk_fields", n,
                cuda::cloud_disk_fields_kernel<T>, a, g, f, mc.sums.fields);
    }
    if (mc.sums.bad)
        cuda::check(cudaMemset(mc.sums.bad, 0, sizeof(int)), "cloud_disk");
}

} // namespace gbkfit

#define INSTANTIATE(T)\
    template void gbkfit::kernels::cloud_disk_evaluate(\
            const DiskArgs<T>&, const GridArgs<T>&, const MCDiskArgs<T>&,\
            const FieldsArgs<T>&);
