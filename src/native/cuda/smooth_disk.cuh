#pragma once

#include <type_traits>

#include "core/components/smooth_disk.hpp"
#include "cuda/atomics.cuh"
#include "cuda/spaxels.cuh"

namespace gbkfit::cuda {

// The blocks of a smooth disk kernel that a multiprocessor holds at once
// at the least (see __launch_bounds__), which bound the registers of a
// thread (of 64K a multiprocessor): 3 of the plain float kernels, without
// the full kinematics or the ring search (those of flat disks), 80
// registers, and 2 of the float kernels with the ring search (those of
// warped disks), 128. The compiler's own choice takes a few more and holds
// a block less: at these bounds, the kernels of thick disks spill a little,
// and still run faster. The others (of double, twice the registers, or of
// the full kinematics) keep the compiler's choice, as they would spill
// more.
template<typename T, bool FullKinematics, bool RingSearch>
constexpr int SMDISK_MIN_BLOCKS =
        !std::is_same_v<T, float> || FullKinematics ? 1
        : RingSearch ? 2 : 3;

template<typename T, Output Out, bool FullKinematics, bool RingSearch,
         bool Thick>
__global__ void
__launch_bounds__(
        BLOCK_SIZE, SMDISK_MIN_BLOCKS<T, FullKinematics, RingSearch>)
smooth_disk_kernel(
        GBKFIT_GRID_CONSTANT const DiskArgs<T> a,
        GBKFIT_GRID_CONSTANT const GridArgs<T> g,
        GBKFIT_GRID_CONSTANT const FieldsArgs<T> f)
{
    // Parallelization: per spaxel. A thick disk takes a warp per spaxel,
    // a voxel per lane, ring after ring of the voxels (see
    // warp_spaxel_evaluate). A thin disk takes a thread per spaxel, which
    // evaluates its rings in turn, as on the host. Either adds the light
    // of a spaxel in the same order on every run.
    if constexpr (Thick)
    {
        using Voxel = gbkfit::SmdiskVoxel<
                Out, FullKinematics, RingSearch, true, T>;
        warp_spaxel_evaluate(
                gbkfit::gmodel_smdisk_size_z(a, g), g,
                [&](int x, int y, int z) { return Voxel(x, y, z, a, g, f); });
    }
    else
    {
        int x, y;
        if (!thread_pixel(g.spat_size[0], g.spat_size[1], x, y))
            return;
        gbkfit::gmodel_smdisk_evaluate_spaxel<
                Out, FullKinematics, RingSearch, false>(
                        x, y, 0, a, g, f, LightAdd<add<T>>{});
    }
}

// Launch the kernel (declared in smooth_disk.cu, which picks it)
template<typename T, Output Out, bool FullKinematics, bool RingSearch,
         bool Thick> void
smooth_disk_launch(
        const DiskArgs<T>& a, const GridArgs<T>& g, const FieldsArgs<T>& f)
{
    launch("smooth_disk", spaxel_threads(g, Thick),
            smooth_disk_kernel<T, Out, FullKinematics, RingSearch, Thick>,
            a, g, f);
}

} // namespace gbkfit::cuda

#define INSTANTIATE(T, OUT, FULL, SEARCH, THICK)\
    template void gbkfit::cuda::smooth_disk_launch<\
            T, gbkfit::Output::OUT, FULL, SEARCH, THICK>(\
            const DiskArgs<T>&, const GridArgs<T>&, const FieldsArgs<T>&);
