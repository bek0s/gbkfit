#pragma once

// What the loops of the host share

#include <vector>

#include <omp.h>

#include "core/components/grid_args.hpp"
#include "core/fixed_sums.hpp"

namespace gbkfit::host {

// An atomic add of a word that returns its old value (see fixed_add)
inline unsigned long long
atomic_add_word(unsigned long long* addr, unsigned long long val)
{
    unsigned long long old;
    #pragma omp atomic capture
    { old = addr[0]; addr[0] += val; }
    return old;
}

// A plain add, for outputs that one thread writes to
template<typename T> inline void
add(T* addr, T val)
{
    addr[0] += val;
}

// The sum of term(i) for i in [0, size), in double precision: each thread
// sums its share of the terms (the same share on every run), and their
// sums add up in the order of the threads, so the sum is the same bits
// every run (an OpenMP reduction adds them up in the order the threads
// finish)
template<typename TermT> double
ordered_sum(int size, TermT term)
{
    std::vector<double> sums(omp_get_max_threads(), 0.0);
    #pragma omp parallel
    {
        double sum = 0;
        #pragma omp for schedule(static)
        for (int i = 0; i < size; ++i)
            sum += term(i);
        sums[omp_get_thread_num()] = sum;
    }
    double sum = 0;
    for (const double partial : sums)
        sum += partial;
    return sum;
}

// Add the sums of a plane to out, and set them back to 0 (see
// gbkfit::fixed_merge)
template<typename T> void
fixed_merge(const FixedPlane<T>& p, T* out)
{
    // Parallelization: per sum
    #pragma omp parallel for
    for (long long idx = 0; idx < p.size; ++idx)
        gbkfit::fixed_merge(p, idx, out);
}

// Call evaluate(x, y) for each spaxel of the grid g in parallel. Each
// thread evaluates the voxels of its spaxels in turn, so their light is
// added to the spaxel without atomics, and in the same order on every run.
// The spaxels off a component take little time: chunks are handed out as
// threads become free.
template<typename T, typename F> void
for_each_spaxel(const GridArgs<T>& g, F evaluate)
{
    #pragma omp parallel for collapse(2) schedule(dynamic, 16)
    for (int y = 0; y < g.spat_size[1]; ++y)
        for (int x = 0; x < g.spat_size[0]; ++x)
            evaluate(x, y);
}

} // namespace gbkfit::host
