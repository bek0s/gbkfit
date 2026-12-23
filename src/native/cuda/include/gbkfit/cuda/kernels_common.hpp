#pragma once

// What the kernels of every family share (see kernels_*.hpp)

#include <cassert>
#include <cmath>
#include <iostream>
#include <type_traits>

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

template<typename T> inline constexpr void
atomic_add(T* addr, T val)
{
    atomicAdd(addr, val);
}

// An atomic add of a word (unsigned long long) that returns its old
// value (see fixed_add). (A template, as atomic_add: a device function
// that host code can name.)
template<typename W> inline constexpr W
atomic_add_word(W* addr, W val)
{
    return atomicAdd(addr, val);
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

} // namespace gbkfit::cuda::kernels
