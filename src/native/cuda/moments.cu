#include "core/moments/moments.hpp"
#include "cuda/launch.cuh"
#include "kernels.hpp"

namespace gbkfit::cuda {

// The spectrum of a pixel is read from the cube (the pixel of each
// channel): the threads of a warp read adjacent values

template<typename T> __global__ void
moments_kernel(MomentsArgs<T> a)
{
    // Parallelization: per pixel
    int x, y;
    if (!thread_pixel(a.size[0], a.size[1], x, y))
        return;

    const int pixel = thread_item();
    moments_spectrum(
            x, y, a.cube_d + pixel, a.cube_w ? a.cube_w + pixel : nullptr,
            a.size[0] * a.size[1], a);
}

template<bool Hermite, typename T> __global__ void
moments_gaussian_kernel(MomentsArgs<T> a)
{
    // Parallelization: per pixel
    int x, y;
    if (thread_pixel(a.size[0], a.size[1], x, y))
        moments_gaussian<Hermite>(
                x, y, a.cube_d + thread_item(), a.size[0] * a.size[1], a);
}

} // namespace gbkfit::cuda

namespace gbkfit::kernels {

template<typename T> void
moments_evaluate(const MomentsArgs<T>& a)
{
    cuda::launch("moments", 1LL * a.size[0] * a.size[1],
            cuda::moments_kernel<T>, a);
}

template<typename T> void
moments_evaluate_gaussian(const MomentsArgs<T>& a, bool hermite)
{
    cuda::launch(hermite ? "moments_gauss_hermite" : "moments_gaussian",
            1LL * a.size[0] * a.size[1],
            hermite ? cuda::moments_gaussian_kernel<true, T>
                    : cuda::moments_gaussian_kernel<false, T>, a);
}

template void moments_evaluate(const MomentsArgs<float>&);
template void moments_evaluate(const MomentsArgs<double>&);
template void moments_evaluate_gaussian(const MomentsArgs<float>&, bool);
template void moments_evaluate_gaussian(const MomentsArgs<double>&, bool);

} // namespace gbkfit::kernels
