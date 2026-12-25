#include <algorithm>
#include <stdexcept>
#include <type_traits>

#include "core/orbits/orbits.hpp"
#include "cuda/atomics.cuh"
#include "cuda/launch.cuh"
#include "kernels.hpp"

namespace gbkfit::cuda {

// The stack of a thread of the orbit kernels (bytes)
constexpr size_t ORBITS_STACK = 4096;

template<typename T> __global__ void
orbits_potential_kernel(
        PotentialArgs<T> p, int n, const T* points, T* potential, T* forces)
{
    // Parallelization: per point
    const long long i = thread_item();
    if (i < n)
        orbits_potential_point(i, p, points, potential, forces);
}

// Integrate the count orbits of a chunk, from orbit first, and keep their
// samples (see orbits_trajectory)
template<typename T> __global__ void
orbits_trajectories_kernel(
        GBKFIT_GRID_CONSTANT const OrbitArgs<T> a, int first, int count)
{
    // Parallelization: per orbit
    const long long i = thread_item();
    if (i < count)
        orbits_trajectory(first + i, a, a.samples + 6LL * a.nsamples * i);
}

// The unit of the records of orbits in shared memory (see
// orbits_record_kernel): they add up as integers in it, so that their sums do
// not depend on the order of the additions (each record of an orbit, a
// fraction of its light or its time, is at most about 2: its integers
// are at most 2^57 or so, of the 2^63 of a long long)
constexpr double ORBITS_RECORD_UNIT = 0x1p-56;

// Add a record to an integer of records in shared memory (see
// ORBITS_RECORD_UNIT; in its own precision: float64 is slow on most GPUs)
template<typename T> __device__ inline void
orbits_record_add(unsigned long long* addr, T val)
{
    long long record;
    if constexpr (std::is_same_v<T, float>)
        record = __float2ll_rn(val * float(1 / ORBITS_RECORD_UNIT));
    else
        record = __double2ll_rn(val * (1 / ORBITS_RECORD_UNIT));
    atomicAdd(addr, (unsigned long long)record);
}

// Record the orbits of a chunk, from orbit first, from their samples (see
// orbits_trajectory) into their outputs (see OrbitArgs), and add them to
// the sums of the spectra and of the moments of the cells: each orbit by a
// block, whose threads share out its samples and their copies, and add its
// records (and its twin's) in shared memory, as integers (see
// ORBITS_RECORD_UNIT), those of ntile targets at a time (as many as it
// holds), then write them out (the bandwidth of the global memory would
// bound threads that add each record there)
template<typename T> __global__ void
orbits_record_kernel(
        GBKFIT_GRID_CONSTANT const OrbitArgs<T> a, int first, int ntile)
{
    // Parallelization: per orbit (block), and per copy of its samples
    // (thread)
    extern __shared__ unsigned long long shared[];
    const int k = first + blockIdx.x;
    const T* samples = a.samples + 6LL * a.nsamples * blockIdx.x;
    const int twins = a.twins ? 2 : 1;
    const long long orbit = (long long)k * twins;
    const int width = a.order + 2;
    const int ncells = a.cells ? a.ncell_r * a.ncell_b : 0;
    const int ntargets = a.nsky ? a.ntargets : 0;
    const int ncopies = 2 * a.nphi;
    T sky[3][3];
    orbits_sky(a, sky);

    // (the cells with the first tile; none without targets)
    for (int tile = 0; tile == 0 || tile < ntargets; tile += ntile)
    {
        OrbitRows<unsigned long long> rows;
        rows.first = tile;
        rows.last = min(tile + ntile, ntargets);
        const int size = a.moments ? (rows.last - rows.first) * width : 0;
        rows.moments = a.moments ? shared : nullptr;
        rows.twin_moments = size;
        rows.cells = a.cells && tile == 0 ? shared + twins * size : nullptr;
        rows.twin_cells = ncells;
        const int nshared = twins * (size + (rows.cells ? ncells : 0));
        for (int i = threadIdx.x; i < nshared; i += blockDim.x)
            shared[i] = 0;
        __syncthreads();

        for (long long i = threadIdx.x; i < (long long)a.nsamples * ncopies;
             i += blockDim.x)
        {
            const int n = int(i / ncopies);
            const int c = int(i % ncopies);
            const T* sample = samples + 6LL * n;
            if (isnan(sample[0]))
                continue;
            if (c == 0 && tile == 0 && (rows.cells || a.cell_moments))
                orbits_record_cell<
                        atomic_add_word<unsigned long long>,
                        orbits_record_add<T>>(
                                k, sample, sample + 3, a, rows);
            if (a.nsky)
                orbits_record_copy<
                        atomic_add_word<unsigned long long>,
                        orbits_record_add<T>>(
                                k, n, c, sample, sample + 3, sky, a, rows);
        }
        __syncthreads();

        // (the records of the orbit, then those of its twin)
        const auto value = [](unsigned long long record) {
            return T((long long)record * ORBITS_RECORD_UNIT);
        };
        for (int i = threadIdx.x; i < twins * size; i += blockDim.x)
        {
            const long long row = (orbit + i / size) * ntargets + rows.first;
            a.moments[row * width + i % size] = value(shared[i]);
        }
        for (int i = threadIdx.x; rows.cells && i < twins * ncells;
             i += blockDim.x)
            a.cells[orbit * ncells + i] = value(rows.cells[i]);
        __syncthreads();
    }
}

} // namespace gbkfit::cuda

namespace gbkfit::kernels {

template<typename T> void
orbits_potential(
        const PotentialArgs<T>& p, int n, const T* points,
        T* potential, T* forces)
{
    cuda::launch("orbits_potential", n, cuda::orbits_potential_kernel<T>,
            p, n, points, potential, forces);
}

// A chunk at a time: its orbits integrated, one per thread, in blocks of a
// warp (an orbit is long, and a library has thousands, not millions, so
// small blocks spread them over all the multiprocessors), then recorded,
// one per block (see orbits_record_kernel), with as many targets at a
// time as the shared memory of a block holds (of a long long each)
template<typename T> void
orbits_integrate(const OrbitArgs<T>& a)
{
    // (the stages of a step of DOP853 of each thread, 13 of 6 values, need
    // more than the 1 KiB of stack of a thread by default)
    size_t stack;
    cuda::check(cudaDeviceGetLimit(&stack, cudaLimitStackSize),
            "cudaDeviceGetLimit");
    if (stack < cuda::ORBITS_STACK)
        cuda::check(
                cudaDeviceSetLimit(cudaLimitStackSize, cuda::ORBITS_STACK),
                "cudaDeviceSetLimit");
    int device, max_shared;
    cuda::check(cudaGetDevice(&device), "cudaGetDevice");
    cuda::check(cudaDeviceGetAttribute(
            &max_shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, device),
            "cudaDeviceGetAttribute");
    const int twins = a.twins ? 2 : 1;
    const long long ncells = a.cells ? a.ncell_r * a.ncell_b : 0;
    const long long width = a.moments ? a.order + 2 : 0;
    const int ntargets = a.nsky ? a.ntargets : 0;
    int ntile = std::max(ntargets, 1);
    if (width) {
        const long long room = max_shared / 8 - twins * ncells;
        ntile = int(std::min<long long>(ntile, room / (twins * width)));
        if (ntile < 1) {
            throw std::runtime_error(
                    "orbits_integrate failed: the cells of an orbit do not "
                    "fit in the shared memory of a block");
        }
    }
    const size_t shared = 8 * twins * (ntile * width + ncells);
    for (int first = 0; first < a.norbits; first += a.nchunk) {
        const int count = std::min(a.nchunk, a.norbits - first);
        // (none if the samples are those of the last integration)
        if (!a.record_only) {
            cuda::launch_blocks("orbits_trajectories", count, 32,
                    cuda::orbits_trajectories_kernel<T>, a, first, count);
        }
        cuda::launch_grid("orbits_record", count, cuda::BLOCK_SIZE, shared,
                cuda::orbits_record_kernel<T>, a, first, ntile);
    }
    if (a.spectra)
        cuda::fixed_merge(a.spectra_sums, a.spectra);
    if (a.cell_moments)
        cuda::fixed_merge(a.cell_moments_sums, a.cell_moments);
    if (a.sums_bad)
        cuda::check(
                cudaMemset(a.sums_bad, 0, sizeof(int)), "orbits_integrate");
}

template void orbits_potential(
        const PotentialArgs<float>&, int, const float*, float*, float*);
template void orbits_potential(
        const PotentialArgs<double>&, int, const double*, double*, double*);
template void orbits_integrate(const OrbitArgs<float>&);
template void orbits_integrate(const OrbitArgs<double>&);

} // namespace gbkfit::kernels
