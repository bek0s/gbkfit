#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform_reduce.h>

#include "core/objective/objective.hpp"
#include "cuda/launch.cuh"
#include "kernels.hpp"

namespace gbkfit::cuda {

template<typename T> __global__ void
objective_residual_kernel(ResidualArgs<T> a)
{
    // Parallelization: per value
    const long long i = thread_item();
    if (i < a.size)
        objective_residual(i, a);
}

template<typename T> __global__ void
objective_amplitude_sums_kernel(AmplitudeArgs<T> a)
{
    // Parallelization: per spectrum (see AmplitudeArgs): along the first
    // axis, the threads of a warp read adjacent values of each channel
    const long long s = thread_item();
    if (s >= 1LL * a.nouter * a.ninner)
        return;

    const long long first = s / a.ninner * a.nchannels * a.ninner
            + s % a.ninner;
    double sum_a = 0, sum_b = 0;
    for (int c = 0; c < a.nchannels; ++c)
        objective_amplitude_terms(first + 1LL * c * a.ninner, a, sum_a, sum_b);
    a.a[s] = sum_a;
    a.b[s] = sum_b;
}

// The term of a residual in their sum
template<typename T>
struct ResidualTerm
{
    bool squared;

    __host__ __device__ double
    operator()(T residual) const
    {
        const double r = residual;
        return squared ? r * r : fabs(r);
    }
};

// The term of the value i in a noise residual
template<typename T>
struct NoiseTerm
{
    NoiseArgs<T> args;

    __host__ __device__ double
    operator()(int i) const
    {
        return objective_noise_term(i, args);
    }
};

// The sum of term(first[i]) for i < size, in double precision, into sum
// (on the device)
template<typename FirstT, typename TermT> void
reduce(const char* name, FirstT first, int size, TermT term, double* sum)
{
    const double result = thrust::transform_reduce(
            thrust::device, first, first + size, term, 0.0,
            thrust::plus<double>());
    check(cudaMemcpy(sum, &result, sizeof(double), cudaMemcpyHostToDevice),
          name);
}

} // namespace gbkfit::cuda

namespace gbkfit::kernels {

template<typename T> void
objective_residual(const ResidualArgs<T>& a)
{
    cuda::launch("objective_residual", a.size,
            cuda::objective_residual_kernel<T>, a);
}

template<typename T> void
objective_residual_sum(
        const T* residual, int size, bool squared, double* sum)
{
    cuda::reduce("objective_residual_sum", residual, size,
            cuda::ResidualTerm<T>{squared}, sum);
}

template<typename T> void
objective_amplitude_sums(const AmplitudeArgs<T>& a)
{
    cuda::launch("objective_amplitude_sums", 1LL * a.nouter * a.ninner,
            cuda::objective_amplitude_sums_kernel<T>, a);
}

template<typename T> void
objective_noise_sum(const NoiseArgs<T>& a, double* sum)
{
    cuda::reduce("objective_noise_sum", thrust::counting_iterator<int>(0),
            a.size, cuda::NoiseTerm<T>{a}, sum);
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
