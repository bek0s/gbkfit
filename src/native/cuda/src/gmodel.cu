#include "gbkfit/cuda/kernels_gmodel.hpp"
#include "launch.cuh"
#include "gbkfit/cuda/wrapper_gmodel.hpp"

namespace gbkfit::cuda {

template<typename T> void
GModelWrapper<T>::gmodel_opacity_accumulate(
        int size_x, int size_y, int size_z, T* opacity)
{
    const int n = size_x * size_y;
    launch("gmodel_opacity_accumulate", n,
            kernels::gmodel_opacity_accumulate<T>,
            size_x, size_y, size_z, opacity);
}

template<typename T> void
GModelWrapper<T>::gmodel_transfer_march(const TransferArgs<T>& a)
{
    const long long n = 1LL * a.spat_size[0] * a.spat_size[1]
            * kernels::transfer_chunks(a);
    launch("gmodel_transfer_march", n,
            a.tau ? kernels::gmodel_transfer_march<T, true>
                  : kernels::gmodel_transfer_march<T, false>,
            a);
    if (a.opacity) {
        launch("gmodel_transfer_opacity_front",
                1LL * a.spat_size[0] * a.spat_size[1],
                kernels::gmodel_transfer_opacity_front<T>, a);
    }
}

template<typename T> void
GModelWrapper<T>::gmodel_transfer_transmission(
        int nx, int ny, int nrows, int nopacity,
        const T* opacity_front, const T* ratios, const T* tau, T* out)
{
    launch("gmodel_transfer_transmission", 1LL * nx * ny * nrows,
            kernels::gmodel_transfer_transmission<T>,
            nx, ny, nrows, nopacity, opacity_front, ratios, tau, out);
}

template<typename T> void
GModelWrapper<T>::gmodel_disk_traits_evaluate(const DiskTraitsArgs<T>& a)
{
    launch("gmodel_disk_traits_evaluate", a.npoints,
            kernels::gmodel_disk_traits_evaluate<T>, a);
}

// The members of the components are in files of their own
#define INSTANTIATE(T)\
    template void GModelWrapper<T>::gmodel_opacity_accumulate(\
            int, int, int, T*);\
    template void GModelWrapper<T>::gmodel_transfer_march(\
            const TransferArgs<T>&);\
    template void GModelWrapper<T>::gmodel_transfer_transmission(\
            int, int, int, int, const T*, const T*, const T*, T*);\
    template void GModelWrapper<T>::gmodel_disk_traits_evaluate(\
            const DiskTraitsArgs<T>&);
INSTANTIATE(float)
INSTANTIATE(double)
#undef INSTANTIATE

} // namespace gbkfit::cuda
