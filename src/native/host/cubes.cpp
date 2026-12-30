#include "core/cubes/cubes.hpp"
#include "kernels.hpp"

namespace gbkfit::kernels {

template<typename T> void
cube_downscale(const DownscaleArgs<T>& a)
{
    #pragma omp parallel for collapse(3)
    for (int z = 0; z < a.dst_size[2]; ++z)
        for (int y = 0; y < a.dst_size[1]; ++y)
            for (int x = 0; x < a.dst_size[0]; ++x)
                gbkfit::cube_downscale(x, y, z, a);
}

template<typename T> void
cube_convolve_z(const ConvolveArgs<T>& a, T* cube)
{
    // Parallelization: per row of the cube
    #pragma omp parallel for collapse(2)
    for (int z = 0; z < a.size[2]; ++z)
        for (int y = 0; y < a.size[1]; ++y)
            cube_convolve_z_row(y, z, a);

    const long long n = 1LL * a.size[0] * a.size[1] * a.size[2];
    #pragma omp parallel for
    for (long long i = 0; i < n; ++i)
        cube[i] = a.dst[i];
}

template<typename T> void
cube_regions_sum(const RegionsArgs<T>& a)
{
    #pragma omp parallel for collapse(2)
    for (int z = 0; z < a.size_z; ++z)
        for (int r = 0; r < a.nregions; ++r)
            gbkfit::cube_regions_sum(r, z, a);
}

template<typename T> void
cube_means(const MeansArgs<T>& a)
{
    #pragma omp parallel for collapse(3)
    for (int z = 0; z < a.size[2]; ++z)
        for (int y = 0; y < a.size[1]; ++y)
            for (int x = 0; x < a.size[0]; ++x)
                gbkfit::cube_means(x, y, z, a);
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
