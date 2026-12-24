#pragma once

// What the kernels of every family share (see kernels_*.hpp)

#include <cassert>
#include <cmath>
#include <iostream>
#include <type_traits>

#include <gbkfit/utilities/fixedsums.hpp>

// A kernel parameter that the kernel reads where it is, without a copy
// to local memory: the disk kernels take the address of their arguments,
// and a copy of DiskArgs and GridArgs costs each thread hundreds of bytes
// of stack.
// (__grid_constant__ needs compute capability 7.0; older architectures
// keep the copy.)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
#define GBKFIT_GRID_CONSTANT
#else
#define GBKFIT_GRID_CONSTANT __grid_constant__
#endif

namespace gbkfit::cuda::kernels {

// A plain add, for outputs that one thread writes to
template<typename T> inline constexpr void
add(T* addr, T val)
{
    addr[0] += val;
}

// An atomic add of a word (unsigned long long) that returns its old
// value (see fixed_add). (A template: a device function that host code
// can name.)
template<typename W> inline constexpr W
atomic_add_word(W* addr, W val)
{
    return atomicAdd(addr, val);
}

template<typename T> __global__ void
fixed_merge(FixedPlane<T> p, T* out)
{
    // Parallelization: per sum (see gbkfit::fixed_merge)
    const long long tid = 1LL * blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= p.size)
        return;

    gbkfit::fixed_merge(p, tid, out);
}

// The voxel (x, y, z) of the thread of a kernel of one thread per voxel of
// size_x x size_y x size_z voxels, if the thread has one (64-bit indices:
// there can be more voxels than an int holds)
__device__ inline bool
thread_voxel(int size_x, int size_y, int size_z, int& x, int& y, int& z)
{
    const long long tid = 1LL * blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= 1LL * size_x * size_y * size_z)
        return false;
    x = tid % size_x;
    y = tid / size_x % size_y;
    z = tid / (1LL * size_x * size_y);
    return true;
}

// The threads of a block of a kernel (see launch.cuh), which the launch
// bounds of the kernels assume (see __launch_bounds__)
constexpr int BLOCK_SIZE = 256;

// The threads of a warp
constexpr int WARP_SIZE = 32;

// The spaxel (x, y) of the warp of the thread of a kernel of one warp per
// spaxel of size_x x size_y spaxels, if the warp has one, and the lane of
// the thread in the warp. (The blocks must hold whole warps: then every
// lane of a warp has the same answer.)
__device__ inline bool
warp_spaxel(int size_x, int size_y, int& x, int& y, int& lane)
{
    const long long tid = 1LL * blockIdx.x * blockDim.x + threadIdx.x;
    const long long warp = tid / WARP_SIZE;
    lane = tid % WARP_SIZE;
    if (warp >= 1LL * size_x * size_y)
        return false;
    x = warp % size_x;
    y = warp / size_x;
    return true;
}

// The sum of value over the lanes of a warp, in lane 0: in pairs, in the
// same order on every run (a tree), unlike atomic adds. Every lane must
// call it.
template<typename T> __device__ inline T
warp_sum(T value)
{
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
        value += __shfl_down_sync(0xffffffffu, value, offset);
    return value;
}

// The least and the greatest value over the lanes of a warp, in every
// lane. Every lane must call them.
__device__ inline int
warp_min(int value)
{
    for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2)
        value = min(value, __shfl_xor_sync(0xffffffffu, value, mask));
    return value;
}

__device__ inline int
warp_max(int value)
{
    for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2)
        value = max(value, __shfl_xor_sync(0xffffffffu, value, mask));
    return value;
}

} // namespace gbkfit::cuda::kernels
