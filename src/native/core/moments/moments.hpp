#pragma once

// Moment maps of a cube, and those of the lines fitted to its spectra

#include <algorithm>
#include <cmath>

#include "core/constants.hpp"
#include "core/indices.hpp"
#include "core/math/basics.hpp"

namespace gbkfit {

// The moments of the given orders (sorted) of the spectrum of the pixel
// (x, y) of a cube: its flux (order 0), mean velocity (1), dispersion
// (2), and central moments (above 2); with the weights of the spectrum,
// their flux-weighted mean (mmaps_w). The spectra whose moment 0 is not
// above the cutoff are masked (0 in mmaps_m), and with orders from 2,
// those whose variance is negative (e.g. the faint ringing of a
// convolution), which have no dispersion: their moments from order 1 are
// NaN (moment 0, their flux, keeps its value, so that a model without
// flux where the data have some is compared with them; the objective
// gives the NaN moments a penalty). The channels of the spectrum
// (and of its weights) are stride values apart: the spectrum can be in
// the cube or in a contiguous copy. The sums are in channels from the
// centre of the axis, so that their precision does not depend on its
// velocities.
//
// Precision: in float32, the moments of the faint wings of a convolved
// cube (below about 1e-4 of its peak) are off by up to a few km/s. The
// error is in the cube, from the rounding of the float32 FFT convolution
// (about 1e-7 of the peak), not in these sums: float64 sums over the
// float32 cube give the same moments (tested 2026-10-10). A float64
// model, or a float64 convolution of float32 models (the observations'
// fft_dtype, float64 by default), fixes them.
template<typename T> constexpr void
dmodel_mmaps_moments(
        int x, int y,
        int size_x, int size_y, int size_z,
        T step_z, T zero_z,
        const T* spectrum_d, const T* spectrum_w, int stride,
        T cutoff, int norders, const int* orders,
        T* mmaps_d, T* mmaps_m, T* mmaps_w)
{
    const int idx_2d = index_2d_to_1d(x, y, size_x);

    // Moment orders are assumed to be sorted
    const int max_order = orders[norders - 1];

    // The flux and the mean channel, from the centre of the axis
    const T centre = T(size_z - 1) / 2;
    T flux_sum = 0, mean_sum = 0;
    for (int z = 0; z < size_z; ++z)
    {
        T i = spectrum_d[z * stride];
        flux_sum += i;
        mean_sum += i * (z - centre);
    }
    const T m0 = flux_sum * step_z;
    const T mean = mean_sum / flux_sum;
    bool valid = std::abs(m0) > cutoff;

    // The variance about the mean channel
    T variance = 0;
    if (valid && max_order >= 2)
    {
        T variance_sum = 0;
        for (int z = 0; z < size_z; ++z)
        {
            T i = spectrum_d[z * stride];
            variance_sum += i * (z - centre - mean) * (z - centre - mean);
        }
        variance = variance_sum / flux_sum;
        valid = variance >= 0;
    }
    mmaps_m[idx_2d] = valid;

    // The weight: its flux-weighted mean (its plain mean in a masked
    // spectrum, whose moment 0 still counts)
    T w_sum = 0, w_plain_sum = 0;
    for (int z = 0; spectrum_w && z < size_z; ++z)
    {
        T i = spectrum_d[z * stride];
        T w = spectrum_w[z * stride];
        w_sum += w * i;
        w_plain_sum += w;
    }
    if (spectrum_w)
    {
        mmaps_w[idx_2d] = valid ? w_sum / flux_sum : w_plain_sum / size_z;
    }

    // The moments of the given orders, in the units of the spectral axis:
    // moment 0 (the flux) always, the others only if not masked (NaN: the
    // model has no velocity where it has no flux)
    for (int m = 0; m < norders; ++m)
    {
        const int order = orders[m];
        T value = NAN;
        if (order == 0)
        {
            value = m0;
        }
        else if (valid && order == 1)
        {
            value = (zero_z + centre * step_z) + mean * step_z;
        }
        else if (valid && order == 2)
        {
            value = std::sqrt(variance) * std::abs(step_z);
        }
        else if (valid)
        {
            T mn_sum = 0;
            for (int z = 0; z < size_z; ++z)
            {
                T i = spectrum_d[z * stride];
                mn_sum += i * ipow(z - centre - mean, order);
            }
            value = mn_sum / flux_sum * ipow(step_z, order);
        }
        mmaps_d[index_3d_to_1d(x, y, m, size_x, size_y)] = value;
    }
}

// A spectrum of size channels, stride values apart, read in units of
// scale: the fits below are made in units of its largest value, so that
// they do not depend on those of the cube (in float32, the normal
// equations of a line of 1e-20 underflow). A channel without a value
// (NaN) is missing: the fits leave it out.
template<typename T>
struct dmodel_spectrum
{
    int size;
    const T* values;
    int stride;
    T scale;

    constexpr T
    operator()(int z) const {
        return values[z * stride] / scale;
    }

    constexpr bool
    missing(int z) const {
        return std::isnan(values[z * stride]);
    }
};

// The sum of the squared residuals of the Gaussian a exp(-(k - c)^2 / (2
// s^2)) (channel units) and a spectrum
template<typename T> constexpr T
dmodel_gaussian_sse(const dmodel_spectrum<T>& spectrum, T a, T c, T s)
{
    T sse = 0;
    for (int z = 0; z < spectrum.size; ++z)
    {
        if (spectrum.missing(z))
            continue;
        const T u = (z - c) / s;
        const T r = a * std::exp(T{-0.5} * u * u) - spectrum(z);
        sse += r * r;
    }
    return sse;
}

// Whether the Gaussian a exp(-(k - c)^2 / (2 s^2)) (channel units) is
// one of a line of a spectrum of size_z channels: bright (a > 0), centred
// within the channels (from -0.5 to size_z - 0.5), and not wider than
// them (0 < s <= size_z)
template<typename T> constexpr bool
dmodel_gaussian_in_band(int size_z, T a, T c, T s)
{
    return a > 0 && c >= T{-0.5} && c <= size_z - T{0.5}
        && s > 0 && s <= size_z;
}

// The solution x of the N by N symmetric positive definite system m x =
// b, by Cholesky; false if m is not positive definite
template<int N, typename T> constexpr bool
solve_spd(const T (&m)[N][N], const T (&b)[N], T (&x)[N])
{
    T l[N][N] = {};
    for (int i = 0; i < N; ++i)
    {
        for (int k = 0; k <= i; ++k)
        {
            T sum = m[i][k];
            for (int q = 0; q < k; ++q)
                sum -= l[i][q] * l[k][q];
            if (i != k) {
                l[i][k] = sum / l[k][k];
            } else if (sum > 0) {
                l[i][i] = std::sqrt(sum);
            } else {
                return false;
            }
        }
    }
    T y[N] = {};
    for (int i = 0; i < N; ++i)
    {
        T sum = b[i];
        for (int q = 0; q < i; ++q)
            sum -= l[i][q] * y[q];
        y[i] = sum / l[i][i];
    }
    for (int i = N - 1; i >= 0; --i)
    {
        T sum = y[i];
        for (int q = i + 1; q < N; ++q)
            sum -= l[q][i] * x[q];
        x[i] = sum / l[i][i];
    }
    return true;
}

// The Gaussian a exp(-(k - c)^2 / (2 s^2)) (channel units) fitted to a
// spectrum by least squares (Levenberg-Marquardt) from (a, c, s), which
// it updates. The steps that leave the Gaussians of a line of the
// spectrum (see dmodel_gaussian_in_band) are rejected, as those that do
// not lower the residuals. Return the sum of the squared residuals of the
// fit, or infinity if there is no fit: the start is not one of those
// Gaussians, or no step can be made from it.
template<typename T> constexpr T
dmodel_gaussian_fit(const dmodel_spectrum<T>& spectrum, T& a, T& c, T& s)
{
    constexpr int MAX_ITERATIONS = 100;
    constexpr T TOLERANCE = T{1e-6};
    if (!dmodel_gaussian_in_band(spectrum.size, a, c, s)) {
        return INFINITY;
    }
    T sse = dmodel_gaussian_sse(spectrum, a, c, s);
    T lambda = T{1e-3};
    // The normal equations J^T J and -J^T r of the residuals, made again
    // only when the fit moves (a rejected step only raises the damping)
    T jj[3][3] = {}, jr[3] = {};
    bool moved = true, stepped = false;
    for (int iteration = 0; iteration < MAX_ITERATIONS; ++iteration)
    {
        if (moved)
        {
            for (int p = 0; p < 3; ++p) {
                jr[p] = 0;
                for (int q = 0; q < 3; ++q)
                    jj[p][q] = 0;
            }
            for (int z = 0; z < spectrum.size; ++z)
            {
                if (spectrum.missing(z))
                    continue;
                const T u = (z - c) / s;
                const T g = std::exp(T{-0.5} * u * u);
                const T r = a * g - spectrum(z);
                const T j[3] = {g, a * g * u / s, a * g * u * u / s};
                for (int p = 0; p < 3; ++p) {
                    jr[p] -= j[p] * r;
                    for (int q = 0; q < 3; ++q)
                        jj[p][q] += j[p] * j[q];
                }
            }
            moved = false;
        }
        T m[3][3];
        for (int p = 0; p < 3; ++p)
            for (int q = 0; q < 3; ++q)
                m[p][q] = jj[p][q] * (p == q ? 1 + lambda : 1);
        T delta[3];
        if (!solve_spd(m, jr, delta)) {
            if (!stepped) {
                return INFINITY;
            }
            break;
        }
        const T a_new = a + delta[0];
        const T c_new = c + delta[1];
        const T s_new = s + delta[2];
        const T sse_new = dmodel_gaussian_in_band(
                spectrum.size, a_new, c_new, s_new)
                ? dmodel_gaussian_sse(spectrum, a_new, c_new, s_new)
                : NAN;
        if (sse_new < sse) {
            const bool converged = sse - sse_new <= TOLERANCE * sse;
            a = a_new;
            c = c_new;
            s = s_new;
            sse = sse_new;
            lambda /= 10;
            moved = true;
            stepped = true;
            if (converged) {
                break;
            }
        } else {
            lambda *= 10;
            if (lambda > T{1e10}) {
                break;
            }
        }
    }
    return sse;
}

// The Gauss-Hermite polynomials H3 and H4 of u (van der Marel & Franx
// 1993, as pPXF), and their derivatives
template<typename T> constexpr void
dmodel_hermite(T u, T& h3, T& h4, T& dh3, T& dh4)
{
    const T sqrt3 = std::sqrt(T{3});
    const T sqrt6 = std::sqrt(T{6});
    h3 = (2 * u * u * u - 3 * u) / sqrt3;
    h4 = (4 * u * u * u * u - 12 * u * u + 3) / (2 * sqrt6);
    dh3 = sqrt3 * (2 * u * u - 1);
    dh4 = (8 * u * u * u - 12 * u) / sqrt6;
}

// The value at channel z of the Gauss-Hermite series of p = (a, c, s, h3,
// h4), a exp(-u^2 / 2) (1 + h3 H3(u) + h4 H4(u)) with u = (z - c) / s
// (channel units), and its derivatives by p (in j, if given)
template<typename T> constexpr T
dmodel_gauss_hermite(int z, const T (&p)[5], T* j = nullptr)
{
    const T u = (z - p[1]) / p[2];
    const T g = std::exp(T{-0.5} * u * u);
    T h3 = 0, h4 = 0, dh3 = 0, dh4 = 0;
    dmodel_hermite(u, h3, h4, dh3, dh4);
    const T poly = 1 + p[3] * h3 + p[4] * h4;
    if (j)
    {
        // (d/du of the series, over -s: its derivative by c)
        const T dc = p[0] * g * (u * poly - p[3] * dh3 - p[4] * dh4) / p[2];
        j[0] = g * poly;
        j[1] = dc;
        j[2] = dc * u;
        j[3] = p[0] * g * h3;
        j[4] = p[0] * g * h4;
    }
    return p[0] * g * poly;
}

// The sum of the squared residuals of the Gauss-Hermite series of p (see
// dmodel_gauss_hermite) and a spectrum
template<typename T> constexpr T
dmodel_gauss_hermite_sse(const dmodel_spectrum<T>& spectrum, const T (&p)[5])
{
    T sse = 0;
    for (int z = 0; z < spectrum.size; ++z)
    {
        if (spectrum.missing(z))
            continue;
        const T r = dmodel_gauss_hermite(z, p) - spectrum(z);
        sse += r * r;
    }
    return sse;
}

// The Gauss-Hermite series of p = (a, c, s, h3, h4) (see
// dmodel_gauss_hermite) fitted to a spectrum by least squares
// (Levenberg-Marquardt) from p, which it updates: as dmodel_gaussian_fit,
// the steps whose Gaussian (a, c, s) is not one of a line of the spectrum
// (see dmodel_gaussian_in_band) are rejected, as those that do not lower
// the residuals. Return the sum of the squared residuals of the fit.
template<typename T> constexpr T
dmodel_gauss_hermite_fit(const dmodel_spectrum<T>& spectrum, T (&p)[5])
{
    constexpr int MAX_ITERATIONS = 100;
    constexpr T TOLERANCE = T{1e-6};
    T sse = dmodel_gauss_hermite_sse(spectrum, p);
    T lambda = T{1e-3};
    // The normal equations J^T J and -J^T r of the residuals, made again
    // only when the fit moves (a rejected step only raises the damping)
    T jj[5][5] = {}, jr[5] = {};
    bool moved = true;
    for (int iteration = 0; iteration < MAX_ITERATIONS; ++iteration)
    {
        if (moved)
        {
            for (int i = 0; i < 5; ++i) {
                jr[i] = 0;
                for (int k = 0; k < 5; ++k)
                    jj[i][k] = 0;
            }
            for (int z = 0; z < spectrum.size; ++z)
            {
                if (spectrum.missing(z))
                    continue;
                T j[5];
                const T r = dmodel_gauss_hermite(z, p, j) - spectrum(z);
                for (int i = 0; i < 5; ++i) {
                    jr[i] -= j[i] * r;
                    for (int k = 0; k < 5; ++k)
                        jj[i][k] += j[i] * j[k];
                }
            }
            moved = false;
        }
        T m[5][5];
        for (int i = 0; i < 5; ++i)
            for (int k = 0; k < 5; ++k)
                m[i][k] = jj[i][k] * (i == k ? 1 + lambda : 1);
        T delta[5];
        if (!solve_spd(m, jr, delta)) {
            break;
        }
        T q[5];
        for (int i = 0; i < 5; ++i)
            q[i] = p[i] + delta[i];
        const T sse_new = dmodel_gaussian_in_band(
                spectrum.size, q[0], q[1], q[2])
                ? dmodel_gauss_hermite_sse(spectrum, q)
                : NAN;
        if (sse_new < sse) {
            const bool converged = sse - sse_new <= TOLERANCE * sse;
            for (int i = 0; i < 5; ++i)
                p[i] = q[i];
            sse = sse_new;
            lambda /= 10;
            moved = true;
            if (converged) {
                break;
            }
        } else {
            lambda *= 10;
            if (lambda > T{1e10}) {
                break;
            }
        }
    }
    return sse;
}

// The start of a Gaussian fit (channel units) at the brightest channel of
// a spectrum with a value: its value (a), the channel (c), and the
// dispersion of the width at half the value (s; the crossings of half the
// value interpolated between the channels with a value, or the ends of
// the spectrum, and at least half a channel)
template<typename T> constexpr void
dmodel_gaussian_peak(const dmodel_spectrum<T>& spectrum, T& a, T& c, T& s)
{
    int peak = -1;
    for (int z = 0; z < spectrum.size; ++z)
        if (!spectrum.missing(z) && (peak < 0 || spectrum(z) > spectrum(peak)))
            peak = z;
    a = spectrum(peak);
    const T half = a / 2;
    T lo = 0, hi = spectrum.size - 1;
    for (int z = peak - 1, inner = peak; z >= 0; --z)
    {
        if (spectrum.missing(z))
            continue;
        const T i = spectrum(z);
        if (i < half) {
            lo = z + (half - i) / (spectrum(inner) - i) * (inner - z);
            break;
        }
        inner = z;
    }
    for (int z = peak + 1, inner = peak; z < spectrum.size; ++z)
    {
        if (spectrum.missing(z))
            continue;
        const T i = spectrum(z);
        if (i < half) {
            hi = z - (half - i) / (spectrum(inner) - i) * (z - inner);
            break;
        }
        inner = z;
    }
    // (the FWHM of a Gaussian is 2 sqrt(2 ln 2) = 2.3548 dispersions)
    c = peak;
    s = std::max((hi - lo) / T{2.3548200450309493}, T{0.5});
}

// The moment maps of a Gaussian fitted to the spectrum of the pixel (x,
// y) of a cube by least squares (see dmodel_gaussian_fit), as moments:
// its flux (order 0), centre (1) and dispersion (2), the only orders. The
// fit is of a Gaussian sampled at the centres of the channels, in channel
// units, from two starts: the moments of the spectrum, and its brightest
// channel (see dmodel_gaussian_peak); that of the smaller residuals is
// kept, that from the moments if they are equal. (In noise, the moments
// of the whole spectrum can start the fit far from the line, where it
// falls on a spike of noise or on the wing of a Gaussian beyond the
// spectrum.) The channels without a value (NaN) are left out of the
// moments and the fits. The spectra whose moment 0 is not above the
// cutoff, those with fewer than three channels with a value, and those
// that no Gaussian of a line fits (see dmodel_gaussian_in_band), are
// masked as with the moments (moment 0 is then their flux). The channels
// of the spectrum are stride values apart, as in dmodel_mmaps_moments.
//
// With Hermite, the Gaussian is the start of a fit of a Gauss-Hermite
// series (see dmodel_gauss_hermite_fit, from h3 = h4 = 0), whose terms
// are the orders 3 (h3) and 4 (h4); its flux, centre and dispersion are
// those of the series (orders 0 to 2).
template<bool Hermite, typename T> constexpr void
dmodel_mmaps_gaussian(
        int x, int y,
        int size_x, int size_y, int size_z,
        T step_z, T zero_z,
        const T* spectrum_d, int stride,
        T cutoff, int norders, const int* orders,
        T* mmaps_d, T* mmaps_m)
{
    const int idx_2d = index_2d_to_1d(x, y, size_x);

    // The spectrum in units of its largest absolute value
    dmodel_spectrum<T> spectrum{size_z, spectrum_d, stride, 1};
    T scale = 0;
    int present = 0;
    for (int z = 0; z < size_z; ++z)
    {
        if (spectrum.missing(z))
            continue;
        scale = std::max(scale, std::abs(spectrum(z)));
        present += 1;
    }
    if (scale > 0)
        spectrum.scale = scale;

    // The moments, in channel units (moment 0 in those of the cube)
    T m0 = 0, m1 = 0, m2 = 0;
    for (int z = 0; z < size_z; ++z)
    {
        if (spectrum.missing(z))
            continue;
        const T i = spectrum(z);
        m0 += i;
        m1 += i * z;
    }
    m1 /= m0;
    for (int z = 0; z < size_z; ++z)
    {
        if (spectrum.missing(z))
            continue;
        const T i = spectrum(z);
        m2 += i * (z - m1) * (z - m1);
    }
    m2 = std::sqrt(std::max(m2 / m0, T{0.25}));

    // The fits: amplitude a, centre c and dispersion s
    T a = m0 / (m2 * std::sqrt(2 * PI<T>));
    T c = m1;
    T s = m2;
    m0 *= spectrum.scale;
    bool valid = present >= 3 && std::abs(m0 * step_z) > cutoff;
    if (valid)
    {
        const T sse = dmodel_gaussian_fit(spectrum, a, c, s);
        T a_peak = 0, c_peak = 0, s_peak = 0;
        dmodel_gaussian_peak(spectrum, a_peak, c_peak, s_peak);
        const T sse_peak = dmodel_gaussian_fit(
                spectrum, a_peak, c_peak, s_peak);
        if (sse_peak < sse) {
            a = a_peak;
            c = c_peak;
            s = s_peak;
        }
        valid = sse_peak < INFINITY || sse < INFINITY;
    }
    mmaps_m[idx_2d] = valid;

    // The Gauss-Hermite terms
    T h3 = 0, h4 = 0;
    if constexpr (Hermite)
    {
        if (valid)
        {
            T p[5] = {a, c, s, 0, 0};
            dmodel_gauss_hermite_fit(spectrum, p);
            a = p[0];
            c = p[1];
            s = p[2];
            h3 = p[3];
            h4 = p[4];
        }
    }

    // The moments of the Gaussian, in the units of the spectral axis:
    // moment 0 always (the flux, if no Gaussian fits), the others only if
    // not masked (h3 is of the velocities, odd in them: of the other sign
    // if they fall with the channels)
    for (int m = 0; m < norders; ++m)
    {
        T value = NAN;
        T flux = a * spectrum.scale * s * std::sqrt(2 * PI<T>);
        if constexpr (Hermite)
            flux *= 1 + h4 * std::sqrt(T{6}) / 4;
        if (orders[m] == 0)
            value = valid ? flux * step_z : m0 * step_z;
        else if (valid && orders[m] == 1)
            value = zero_z + c * step_z;
        else if (valid && orders[m] == 2)
            value = s * step_z;
        else if (valid && orders[m] == 3)
            value = step_z < 0 ? -h3 : h3;
        else if (valid && orders[m] == 4)
            value = h4;
        mmaps_d[index_3d_to_1d(x, y, m, size_x, size_y)] = value;
    }
}

} // namespace gbkfit
