#pragma once

// The adds of the kernels to their outputs, plain, atomic and in fixed
// point

#include "core/fixed_sums.hpp"
#include "cuda/launch.cuh"

namespace gbkfit::cuda {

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
fixed_merge_kernel(FixedPlane<T> p, T* out)
{
    // Parallelization: per sum
    const long long tid = thread_item();
    if (tid >= p.size)
        return;

    gbkfit::fixed_merge(p, tid, out);
}

// Add the sums of a plane to out, and set them back to 0 (see
// gbkfit::fixed_merge)
template<typename T> void
fixed_merge(const FixedPlane<T>& p, T* out)
{
    launch("fixed_merge", p.size, fixed_merge_kernel<T>, p, out);
}

} // namespace gbkfit::cuda
