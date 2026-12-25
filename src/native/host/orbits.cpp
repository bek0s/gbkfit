#include <algorithm>

#include "core/orbits/orbits.hpp"
#include "host/parallel.hpp"
#include "kernels.hpp"

namespace gbkfit::kernels {

template<typename T> void
orbits_potential(
        const PotentialArgs<T>& p, int n, const T* points,
        T* potential, T* forces)
{
    #pragma omp parallel for
    for (int i = 0; i < n; ++i)
        orbits_potential_point(i, p, points, potential, forces);
}

// A chunk of orbits at a time: each orbit integrated by one thread, its
// samples kept (see orbits_trajectory), then recorded by one thread (see
// orbits_record_orbit). Their times differ, so they are handed out one by
// one. They add to the sums of the spectra and of the moments of the cells
// atomically, which then go to their outputs.
template<typename T> void
orbits_integrate(const OrbitArgs<T>& a)
{
    for (int first = 0; first < a.norbits; first += a.nchunk) {
        const int last = std::min(first + a.nchunk, a.norbits);

        // None if the samples are those of the last integration
        #pragma omp parallel for schedule(dynamic)
        for (int k = first; k < (a.record_only ? first : last); ++k) {
            orbits_trajectory(
                    k, a, a.samples + 6LL * a.nsamples * (k - first));
        }

        #pragma omp parallel for schedule(dynamic)
        for (int k = first; k < last; ++k) {
            orbits_record_orbit<host::atomic_add_word>(
                    k, a, a.samples + 6LL * a.nsamples * (k - first));
        }
    }
    if (a.spectra)
        host::fixed_merge(a.spectra_sums, a.spectra);
    if (a.cell_moments)
        host::fixed_merge(a.cell_moments_sums, a.cell_moments);
    if (a.sums_bad)
        a.sums_bad[0] = 0;
}

template void orbits_potential(
        const PotentialArgs<float>&, int, const float*, float*, float*);
template void orbits_potential(
        const PotentialArgs<double>&, int, const double*, double*, double*);
template void orbits_integrate(const OrbitArgs<float>&);
template void orbits_integrate(const OrbitArgs<double>&);

} // namespace gbkfit::kernels
