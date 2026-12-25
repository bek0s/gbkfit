#include <algorithm>
#include <cmath>

#include "core/objective/objective.hpp"
#include "host/parallel.hpp"
#include "kernels.hpp"

namespace gbkfit::kernels {

template<typename T> void
objective_residual(const ResidualArgs<T>& a)
{
    #pragma omp parallel for
    for (int i = 0; i < a.size; ++i)
        gbkfit::objective_residual(i, a);
}

template<typename T> void
objective_residual_sum(
        const T* residual, int size, bool squared, double* sum)
{
    sum[0] = host::ordered_sum(size, [&](int i) {
        const double r = residual[i];
        return squared ? r * r : std::abs(r);
    });
}

// Each thread sums a block of the spectra of one o (see AmplitudeArgs)
// channel by channel, reading the values of each channel of the block in
// order (where the spectra are along the first axis, nouter = 1; along the
// last, ninner = 1 and a block is a spectrum)
template<typename T> void
objective_amplitude_sums(const AmplitudeArgs<T>& a)
{
    constexpr int BLOCK = 256;
    const int nblocks = (a.ninner + BLOCK - 1) / BLOCK;
    #pragma omp parallel for
    for (int task = 0; task < a.nouter * nblocks; ++task)
    {
        const int o = task / nblocks;
        const int i0 = (task % nblocks) * BLOCK;
        const int n = std::min(BLOCK, a.ninner - i0);
        double sum_a[BLOCK] = {}, sum_b[BLOCK] = {};
        for (int c = 0; c < a.nchannels; ++c)
        {
            const long long first = (1LL * o * a.nchannels + c) * a.ninner
                    + i0;
            for (int k = 0; k < n; ++k)
                objective_amplitude_terms(first + k, a, sum_a[k], sum_b[k]);
        }
        const long long s0 = 1LL * o * a.ninner + i0;
        for (int k = 0; k < n; ++k)
        {
            a.a[s0 + k] = sum_a[k];
            a.b[s0 + k] = sum_b[k];
        }
    }
}

template<typename T> void
objective_noise_sum(const NoiseArgs<T>& a, double* sum)
{
    sum[0] = host::ordered_sum(a.size, [&](int i) {
        return objective_noise_term(i, a);
    });
}

template void objective_residual(const ResidualArgs<float>&);
template void objective_residual(const ResidualArgs<double>&);
template void objective_residual_sum(const float*, int, bool, double*);
template void objective_residual_sum(const double*, int, bool, double*);
template void objective_amplitude_sums(const AmplitudeArgs<float>&);
template void objective_amplitude_sums(const AmplitudeArgs<double>&);
template void objective_noise_sum(const NoiseArgs<float>&, double*);
template void objective_noise_sum(const NoiseArgs<double>&, double*);

} // namespace gbkfit::kernels
