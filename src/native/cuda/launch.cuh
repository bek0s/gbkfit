#pragma once

// The launch of the kernels, their threads, and what their arguments share

#include <limits>
#include <stdexcept>
#include <string>

// A kernel parameter that the kernel reads where it is, without a copy
// to local memory: the disk kernels take the address of their arguments,
// and a copy of DiskArgs and GridArgs costs each thread hundreds of bytes
// of stack.
// __grid_constant__ needs compute capability 7.0: older architectures keep
// the copy.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
#define GBKFIT_GRID_CONSTANT
#else
#define GBKFIT_GRID_CONSTANT __grid_constant__
#endif

namespace gbkfit::cuda {

// The threads of a block of a kernel, which the launch bounds of the
// kernels assume (see __launch_bounds__)
constexpr int BLOCK_SIZE = 256;

// The threads of a warp
constexpr int WARP_SIZE = 32;

// Turn a cuda error into an exception, which nanobind raises in Python
inline void
check(cudaError_t error, const char* what)
{
    if (error != cudaSuccess) {
        throw std::runtime_error(
                std::string(what) + " failed: " + cudaGetErrorString(error));
    }
}

// Launch a kernel with one thread per item (n items, which can be more
// than an int holds), in blocks of the given size, wait for it to finish,
// and raise any error of its launch or execution
template<typename Kernel, typename... Args> void
launch_blocks(
        const char* name, long long n, int block_size, Kernel kernel,
        Args... args)
{
    if (n <= 0)
        return;
    const long long nblocks = (n + block_size - 1) / block_size;
    if (nblocks > std::numeric_limits<int>::max()) {
        throw std::runtime_error(
                std::string(name) + " failed: too many items ("
                + std::to_string(n) + ")");
    }
    const dim3 bsize(block_size);
    const dim3 gsize(nblocks);
    kernel<<<gsize, bsize>>>(args...);
    check(cudaGetLastError(), name);
    check(cudaDeviceSynchronize(), name);
}

// Launch a kernel in nblocks blocks of the given size, each with the given
// bytes of shared memory, wait for it to finish, and raise any error of
// its launch or execution
template<typename Kernel, typename... Args> void
launch_grid(
        const char* name, int nblocks, int block_size, size_t shared,
        Kernel kernel, Args... args)
{
    if (nblocks <= 0)
        return;
    if (shared > 48 * 1024) {
        check(cudaFuncSetAttribute(
                kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                int(shared)), name);
    }
    kernel<<<nblocks, block_size, shared>>>(args...);
    check(cudaGetLastError(), name);
    check(cudaDeviceSynchronize(), name);
}

// Launch a kernel with one thread per item, in blocks of
// BLOCK_SIZE (see launch_blocks)
template<typename Kernel, typename... Args> void
launch(const char* name, long long n, Kernel kernel, Args... args)
{
    launch_blocks(name, n, BLOCK_SIZE, kernel, args...);
}

// The item of the thread of a kernel of one thread per item, which has none
// if it is not less than their number (the blocks are whole)
__device__ inline long long
thread_item()
{
    return 1LL * blockIdx.x * blockDim.x + threadIdx.x;
}

// The pixel (x, y) of the thread of a kernel of one thread per pixel of an
// image of size_x by size_y pixels, if the thread has one. An image has
// fewer than 2^31 pixels, as any array (see MAX_ARRAY_SIZE of the
// drivers), and a division of 32 bits is much faster than one of 64.
__device__ inline bool
thread_pixel(int size_x, int size_y, int& x, int& y)
{
    const long long item = thread_item();
    if (item >= 1LL * size_x * size_y)
        return false;
    const int pixel = item;
    x = pixel % size_x;
    y = pixel / size_x;
    return true;
}

// The voxel (x, y, z) of the thread of a kernel of one thread per voxel of
// a cube of size_x by size_y by size_z voxels, if the thread has one (see
// thread_pixel)
__device__ inline bool
thread_voxel(int size_x, int size_y, int size_z, int& x, int& y, int& z)
{
    const long long item = thread_item();
    if (item >= 1LL * size_x * size_y * size_z)
        return false;
    const int voxel = item;
    const int row = voxel / size_x;
    x = voxel % size_x;
    y = row % size_y;
    z = row / size_y;
    return true;
}

} // namespace gbkfit::cuda
