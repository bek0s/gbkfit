#pragma once

namespace gbkfit {

// The arguments of the kernels of the objective. The data obs_d have the
// errors obs_e and the mask obs_m, and the model mdl_d the weights mdl_w:
// all but obs_d and mdl_d can be null (errors, masks and weights of 1).
// The noise of an error is times scale, with the jitter in quadrature (see
// objective_noise). Plain data, so that they can be passed by value to a
// cuda kernel.

// The weighted residuals of size values, into res (see objective_residual)
template<typename T>
struct ResidualArgs
{
    const T* obs_d = nullptr;
    const T* obs_e = nullptr;
    const T* obs_m = nullptr;
    const T* mdl_d = nullptr;
    const T* mdl_w = nullptr;
    int size = 0;
    T weight = 1;
    T missing = 0;
    T limit = 0;
    T limit_error = 0;
    T scale = 1;
    T jitter = 0;
    T* res = nullptr;
};

// The sums that the amplitude of each spectrum takes, into a and b (see
// objective_amplitude_terms): of nouter * ninner spectra of nchannels
// values, the value of the channel c of the spectrum s = o * ninner + i at
// (o * nchannels + c) * ninner + i
template<typename T>
struct AmplitudeArgs
{
    const T* obs_d = nullptr;
    const T* obs_e = nullptr;
    const T* obs_m = nullptr;
    const T* mdl_d = nullptr;
    const T* mdl_w = nullptr;
    T scale = 1;
    T jitter = 0;
    int nouter = 0;
    int nchannels = 0;
    int ninner = 0;
    double* a = nullptr;
    double* b = nullptr;
};

// The noise residual of a data item of size values whose noise is fitted
// (see objective_noise_term)
template<typename T>
struct NoiseArgs
{
    const T* obs_e = nullptr;
    const T* obs_m = nullptr;
    const T* mdl_d = nullptr;
    const T* mdl_w = nullptr;
    int size = 0;
    T weight = 1;
    T scale = 1;
    T jitter = 0;
    T scale_minimum = 1;
};

} // namespace gbkfit
