#include "core/transfer/transfer.hpp"
#include "cuda/launch.cuh"
#include "kernels.hpp"

namespace gbkfit::cuda {

template<typename T> __global__ void
opacity_accumulate_kernel(int size_x, int size_y, int size_z, T* opacity)
{
    // Parallelization: per spaxel (the threads of a warp read adjacent
    // values)
    int x, y;
    if (thread_pixel(size_x, size_y, x, y))
        gmodel_opacity_accumulate(x, y, size_x, size_y, size_z, opacity);
}

// The most channels that a thread of the march marches (see
// gmodel_transfer_march): whole channels of the output, of all their
// sub-channels (see TransferArgs::subchannels)
constexpr int TRANSFER_CHUNK = 64;
static_assert(TRANSFER_CHUNK >= TRANSFER_SUBCHANNEL_NUM_MAX);

// The number of channels of the march of a thread
template<typename T> constexpr int
transfer_chunk_size(const TransferArgs<T>& a)
{
    return TRANSFER_CHUNK / a.subchannels * a.subchannels;
}

// The number of chunks of channels of the march of a spectral axis
template<typename T> constexpr int
transfer_chunks(const TransferArgs<T>& a)
{
    const int size = transfer_chunk_size(a);
    return (a.spec_size + size - 1) / size;
}

template<typename T, bool HasLineOpacity> __global__ void
transfer_march_kernel(TransferArgs<T> a)
{
    // Parallelization: per 2d spatial position and chunk of channels.
    // Each thread reads the fields of each voxel once, and adds their light
    // to the channels of its chunk that their lines reach. The threads of
    // a warp are adjacent spaxels of one chunk: they read adjacent fields,
    // which the warps of the other chunks then read from the cache.
    const int nchunks = transfer_chunks(a);
    const long long nthreads = 1LL * a.spat_size[0] * a.spat_size[1]
            * nchunks;
    const long long tid = thread_item();
    if (tid >= nthreads)
        return;

    const int x = tid % a.spat_size[0];
    const int chunk = tid / a.spat_size[0] % nchunks;
    const int y = tid / (1LL * a.spat_size[0] * nchunks);
    const int c0 = chunk * transfer_chunk_size(a);
    const int c1 = std::min(c0 + transfer_chunk_size(a), a.spec_size);

    // With line opacity, the optical depth of the lines in front and of the
    // voxel
    constexpr int nline = HasLineOpacity ? TRANSFER_CHUNK : 1;
    T light[TRANSFER_CHUNK] = {};
    T tau[nline];
    T dk[nline] = {};
    gmodel_transfer_march<HasLineOpacity>(
            x, y, c0, c1, a, light, tau, dk);
    gmodel_transfer_add_light(x, y, c0, c1, a, light);
}

template<typename T> __global__ void
transfer_opacity_front_kernel(TransferArgs<T> a)
{
    // Parallelization: per spaxel
    int x, y;
    if (thread_pixel(a.spat_size[0], a.spat_size[1], x, y))
        gmodel_transfer_opacity_front(x, y, a);
}

template<typename T> __global__ void
transfer_transmission_kernel(TransmissionArgs<T> a)
{
    // Parallelization: per voxel of out
    int x, y, r;
    if (thread_voxel(a.nx, a.ny, a.nrows, x, y, r))
        gmodel_transfer_transmission(x, y, r, a);
}

} // namespace gbkfit::cuda

namespace gbkfit::kernels {

template<typename T> void
opacity_accumulate(int size_x, int size_y, int size_z, T* opacity)
{
    cuda::launch("opacity_accumulate", 1LL * size_x * size_y,
            cuda::opacity_accumulate_kernel<T>,
            size_x, size_y, size_z, opacity);
}

template<typename T> void
transfer_march(const TransferArgs<T>& a)
{
    const long long nspaxels = 1LL * a.spat_size[0] * a.spat_size[1];
    cuda::launch("transfer_march", nspaxels * cuda::transfer_chunks(a),
            a.tau ? cuda::transfer_march_kernel<T, true>
                  : cuda::transfer_march_kernel<T, false>,
            a);
    if (a.opacity) {
        cuda::launch("transfer_opacity_front", nspaxels,
                cuda::transfer_opacity_front_kernel<T>, a);
    }
}

template<typename T> void
transfer_transmission(const TransmissionArgs<T>& a)
{
    cuda::launch("transfer_transmission", 1LL * a.nx * a.ny * a.nrows,
            cuda::transfer_transmission_kernel<T>, a);
}

template void opacity_accumulate(int, int, int, float*);
template void opacity_accumulate(int, int, int, double*);
template void transfer_march(const TransferArgs<float>&);
template void transfer_march(const TransferArgs<double>&);
template void transfer_transmission(const TransmissionArgs<float>&);
template void transfer_transmission(const TransmissionArgs<double>&);

} // namespace gbkfit::kernels
