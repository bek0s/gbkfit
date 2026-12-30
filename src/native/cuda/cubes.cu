#include "core/cubes/cubes.hpp"
#include "cuda/launch.cuh"
#include "kernels.hpp"

namespace gbkfit::cuda {

template<typename T> __global__ void
cube_downscale_kernel(DownscaleArgs<T> a)
{
    // Parallelization: per voxel of dst
    int x, y, z;
    if (thread_voxel(a.dst_size[0], a.dst_size[1], a.dst_size[2], x, y, z))
        cube_downscale(x, y, z, a);
}

template<typename T> __global__ void
cube_convolve_z_kernel(ConvolveArgs<T> a)
{
    // Parallelization: per voxel
    int x, y, z;
    if (thread_voxel(a.size[0], a.size[1], a.size[2], x, y, z))
        cube_convolve_z(x, y, z, a);
}

template<typename T> __global__ void
cube_regions_sum_kernel(RegionsArgs<T> a)
{
    // Parallelization: per region and channel
    int r, z;
    if (thread_pixel(a.nregions, a.size_z, r, z))
        cube_regions_sum(r, z, a);
}

template<typename T> __global__ void
cube_means_kernel(MeansArgs<T> a)
{
    // Parallelization: per pixel and channel
    int x, y, z;
    if (thread_voxel(a.size[0], a.size[1], a.size[2], x, y, z))
        cube_means(x, y, z, a);
}

} // namespace gbkfit::cuda

namespace gbkfit::kernels {

template<typename T> void
cube_downscale(const DownscaleArgs<T>& a)
{
    cuda::launch("cube_downscale",
            1LL * a.dst_size[0] * a.dst_size[1] * a.dst_size[2],
            cuda::cube_downscale_kernel<T>, a);
}

template<typename T> void
cube_convolve_z(const ConvolveArgs<T>& a, T* cube)
{
    const long long n = 1LL * a.size[0] * a.size[1] * a.size[2];
    cuda::launch("cube_convolve_z", n, cuda::cube_convolve_z_kernel<T>, a);
    cuda::check(
            cudaMemcpy(cube, a.dst, sizeof(T) * n, cudaMemcpyDeviceToDevice),
            "cube_convolve_z");
}

template<typename T> void
cube_regions_sum(const RegionsArgs<T>& a)
{
    cuda::launch("cube_regions_sum", 1LL * a.nregions * a.size_z,
            cuda::cube_regions_sum_kernel<T>, a);
}

template<typename T> void
cube_means(const MeansArgs<T>& a)
{
    cuda::launch("cube_means", 1LL * a.size[0] * a.size[1] * a.size[2],
            cuda::cube_means_kernel<T>, a);
}

template void cube_downscale(const DownscaleArgs<float>&);
template void cube_downscale(const DownscaleArgs<double>&);
template void cube_convolve_z(const ConvolveArgs<float>&, float*);
template void cube_convolve_z(const ConvolveArgs<double>&, double*);
template void cube_regions_sum(const RegionsArgs<float>&);
template void cube_regions_sum(const RegionsArgs<double>&);
template void cube_means(const MeansArgs<float>&);
template void cube_means(const MeansArgs<double>&);

} // namespace gbkfit::kernels
