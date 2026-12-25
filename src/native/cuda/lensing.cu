#include "core/lensing/composite.hpp"
#include "core/lensing/layers.hpp"
#include "cuda/launch.cuh"
#include "kernels.hpp"

namespace gbkfit::cuda {

// The threads of a block of the kernels of the layers, which take many
// registers (their loops of complex arithmetic in float64)
constexpr int LENS_BLOCK_SIZE = 128;

template<typename T> __global__ void
lens_composite_kernel(CompositeArgs<T> a)
{
    // Parallelization: per voxel of out
    int x, y, z;
    if (thread_voxel(a.size[0], a.size[1], a.size[2], x, y, z))
        lens_composite(x, y, z, a);
}

template<typename T> __global__ void
lens_elliptical_kernel(
        int npoints, const T* x, const T* y, LensEllipse<T> ellipse,
        T* alpha_x, T* alpha_y)
{
    // Parallelization: per point
    const long long i = thread_item();
    if (i < npoints)
        lens_elliptical_point(x[i], y[i], ellipse, alpha_x[i], alpha_y[i]);
}

template<typename T> __global__ void
lens_band_kernel(
        int npoints, const T* x, const T* y, LensBands<T> bands,
        T* alpha_x, T* alpha_y)
{
    // Parallelization: per point
    const long long i = thread_item();
    if (i < npoints)
        lens_band_point(x[i], y[i], bands, alpha_x[i], alpha_y[i]);
}

} // namespace gbkfit::cuda

namespace gbkfit::kernels {

template<typename T> void
lens_composite(const CompositeArgs<T>& a)
{
    cuda::launch("lens_composite", 1LL * a.size[0] * a.size[1] * a.size[2],
            cuda::lens_composite_kernel<T>, a);
}

template<typename T> void
lens_elliptical_deflection(
        int npoints, const T* x, const T* y, const LensEllipse<T>& ellipse,
        T* alpha_x, T* alpha_y)
{
    cuda::launch_blocks(
            "lens_elliptical_deflection", npoints, cuda::LENS_BLOCK_SIZE,
            cuda::lens_elliptical_kernel<T>,
            npoints, x, y, ellipse, alpha_x, alpha_y);
}

template<typename T> void
lens_band_deflection(
        int npoints, const T* x, const T* y, const LensBands<T>& bands,
        T* alpha_x, T* alpha_y)
{
    cuda::launch_blocks(
            "lens_band_deflection", npoints, cuda::LENS_BLOCK_SIZE,
            cuda::lens_band_kernel<T>,
            npoints, x, y, bands, alpha_x, alpha_y);
}

template void lens_composite(const CompositeArgs<float>&);
template void lens_composite(const CompositeArgs<double>&);
template void lens_elliptical_deflection(
        int, const float*, const float*, const LensEllipse<float>&, float*,
        float*);
template void lens_elliptical_deflection(
        int, const double*, const double*, const LensEllipse<double>&, double*,
        double*);
template void lens_band_deflection(
        int, const float*, const float*, const LensBands<float>&, float*,
        float*);
template void lens_band_deflection(
        int, const double*, const double*, const LensBands<double>&, double*,
        double*);

} // namespace gbkfit::kernels
