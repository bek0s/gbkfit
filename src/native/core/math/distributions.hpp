#pragma once

// Distributions along an axis: their function, tail, density, moment and
// random values

#include <algorithm>
#include <cmath>

#include "core/constants.hpp"
#include "core/math/basics.hpp"
#include "core/math/special.hpp"
#include "core/math/truncated.hpp"
#include "core/random.hpp"

namespace gbkfit {

template<typename T> constexpr T
uniform_1d_fun(T x, T a, T b, T c)
{
    return x >= b && x <= c ? a : 0;
}

template<typename T> constexpr T
uniform_1d_cdf(T x, T b, T c)
{
    return x < b ? 0 : (x > c ? 1 : ((x - b) / (c - b)));
}

template<typename T> constexpr T
uniform_1d_pdf(T x, T b, T c)
{
    T a = 1 / (c - b);
    return uniform_1d_fun(x, a, b, c);
}

template<typename T> constexpr T
uniform_1d_rnd(RNG<T>& rng, T b, T c)
{
    return b + rng() * (c - b);
}

// The probability of uniform_wm_1d_pdf beyond the distance u from b on
// one side (see _symmetric_1d_cdf), (c - u) / (2 c) within c
template<typename T> constexpr T
uniform_wm_1d_tail(T u, T c)
{
    return std::max(c - u, T{0}) / (2 * c);
}

template<typename T> constexpr T
uniform_wm_1d_pdf(T x, T b, T c)
{
    return uniform_1d_pdf(x, b - c, b + c);
}

// An antiderivative of (x - b) times the pdf of uniform_wm_1d_pdf (see
// _trunc_1d_window): minus its first moment about b beyond the distance
// |u| on one side, (u - c) (u + c) / (4 c) of u = x - b within [-c, c]
// (u^2 - c^2 loses the precision of a u near c)
template<typename T> constexpr T
uniform_wm_1d_moment(T x, T b, T c)
{
    const T u = std::min(std::max(x - b, -c), c);
    return (u - c) * (u + c) / (4 * c);
}

template<typename T> constexpr T
uniform_wm_1d_pdf_trunc(T x, T b, T c, T xmin, T xmax)
{
    return _trunc_1d_pdf<uniform_1d_pdf<T>, uniform_1d_cdf<T>>(
            xmin, xmax, x, b - c, b + c);
}

template<typename T> constexpr T
uniform_wm_1d_rnd_trunc(RNG<T>& rng, T b, T c, T xmin, T xmax)
{
    return _trunc_1d_rnd<uniform_1d_rnd<T>, uniform_1d_cdf<T>>(
            xmin, xmax, rng, b - c, b + c);
}

// A standard normal random number (Box-Muller)
template<typename T> constexpr T
normal_rnd(RNG<T>& rng)
{
    // In this order on every driver (the operands of an expression are
    // not evaluated in a given order)
    const T u1 = rng();
    const T u2 = rng();
    return std::sqrt(-2 * std::log(u1)) * std::cos(2 * PI<T> * u2);
}

// A random number of the gamma distribution of shape k and scale 1
// (Marsaglia and Tsang 2000; for k < 1, through the shape k + 1)
template<typename T> constexpr T
gamma_rnd(RNG<T>& rng, T k)
{
    const T boost = k < 1 ? std::pow(rng(), 1 / k) : T{1};
    const T d = (k < 1 ? k + 1 : k) - T{1} / 3;
    const T c = 1 / std::sqrt(9 * d);
    while (true)
    {
        const T x = normal_rnd(rng);
        T v = 1 + c * x;
        if (v <= 0)
            continue;
        v = v * v * v;
        const T u = rng();
        if (u < 1 - T{0.0331} * x * x * x * x
                || std::log(u) < T{0.5} * x * x + d * (1 - v + std::log(v)))
            return boost * d * v;
    }
}

template<typename T> constexpr T
exponential_1d_fun(T x, T a, T b, T c)
{
    return a * std::exp(-std::abs(x - b) / c);
}

// The probability of exponential_1d_pdf beyond the distance u from b on
// one side (see _symmetric_1d_cdf), exp(-u / c) / 2
template<typename T> constexpr T
exponential_1d_tail(T u, T c)
{
    return std::exp(-u / c) / 2;
}

template<typename T> constexpr T
exponential_1d_cdf(T x, T b, T c)
{
    return _symmetric_1d_cdf<exponential_1d_tail<T>>(x, b, c);
}

template<typename T> constexpr T
exponential_1d_pdf(T x, T b, T c)
{
    T a = 1 / (2 * c);
    return exponential_1d_fun(x, a, b, c);
}

// An antiderivative of (x - b) times the pdf of exponential_1d_pdf: its
// first moment about b below x, up to a constant (see _trunc_1d_window),
// -(|u| + c) exp(-|u| / c) / 2 of u = x - b
template<typename T> constexpr T
exponential_1d_moment(T x, T b, T c)
{
    const T u = std::abs(x - b);
    return -(u + c) * std::exp(-u / c) / 2;
}

template<typename T> constexpr T
exponential_1d_pdf_trunc(T x, T b, T c, T xmin, T xmax)
{
    return _trunc_1d_pdf<exponential_1d_pdf<T>, exponential_1d_cdf<T>>(
            xmin, xmax, x, b, c);
}

template<typename T> constexpr T
exponential_1d_rnd(RNG<T>& rng, T b, T c)
{
    // Inverse transform sampling of the Laplace distribution,
    // with u uniform in (-0.5, 0.5)
    T u = rng() - T{0.5};
    return b - c * sign(u) * std::log(1 - 2 * std::abs(u));
}

template<typename T> constexpr T
exponential_1d_rnd_trunc(RNG<T>& rng, T b, T c, T xmin, T xmax)
{
    return _trunc_1d_rnd<exponential_1d_rnd<T>, exponential_1d_cdf<T>>(
            xmin, xmax, rng, b, c);
}

template<typename T> constexpr T
gauss_1d_fun(T x, T a, T b, T c)
{
    return a * std::exp(-(x - b) * (x - b) / (2 * c * c));
}

// The probability of gauss_1d_pdf beyond the distance u from b on one
// side (see _symmetric_1d_cdf), erfc(u / (c sqrt(2))) / 2; none of a width
// 0, a step at b
template<typename T> constexpr T
gauss_1d_tail(T u, T c)
{
    return c == 0 ? T{0} : std::erfc(u / (c * std::sqrt(T{2}))) / 2;
}

template<typename T> constexpr T
gauss_1d_cdf(T x, T b, T c)
{
    return _symmetric_1d_cdf<gauss_1d_tail<T>>(x, b, c);
}

// A point x of a Gaussian, as the mass of its tail beyond x: below x if
// x is below the mean, else above (upper). erfc gives these masses with
// the precision of the type even far in the wings, where the cdf is too
// near 0 or 1 for differences of it to be precise (see gauss_1d_mass).
template<typename T>
struct GaussTail
{
    T mass;
    bool upper;
};

template<typename T> constexpr GaussTail<T>
gauss_1d_tail_at(T x, T b, T c)
{
    return {gauss_1d_tail(std::abs(x - b), c), x >= b};
}

// The mass of a Gaussian between two of its points x1 <= x2, given as
// their tails (see gauss_1d_tail_at): a difference of two tails, or one
// minus both, never a difference of two values near 1.
template<typename T> constexpr T
gauss_1d_mass(GaussTail<T> x1, GaussTail<T> x2)
{
    if (x1.upper)
        return x1.mass - x2.mass;
    if (!x2.upper)
        return x2.mass - x1.mass;
    return 1 - x1.mass - x2.mass;
}

template<typename T> constexpr T
gauss_1d_pdf(T x, T b, T c)
{
    T a = 1 / (c * std::sqrt(2 * PI<T>));
    return gauss_1d_fun(x, a, b, c);
}

// An antiderivative of (x - b) times the pdf of gauss_1d_pdf: its first
// moment about b below x, up to a constant (see _trunc_1d_window), -c^2
// times its pdf; 0 of a width 0, a step at b (as for gauss_1d_cdf)
template<typename T> constexpr T
gauss_1d_moment(T x, T b, T c)
{
    return c == 0 ? T{0} : -c * c * gauss_1d_pdf(x, b, c);
}

template<typename T> constexpr T
gauss_1d_pdf_trunc(T x, T b, T c, T xmin, T xmax)
{
    return _trunc_1d_pdf<gauss_1d_pdf<T>, gauss_1d_cdf<T>>(
            xmin, xmax, x, b, c);
}

template<typename T> constexpr T
gauss_1d_rnd(RNG<T>& rng, T b, T c)
{
    return b + c * normal_rnd(rng);
}

template<typename T> constexpr T
gauss_1d_rnd_trunc(RNG<T>& rng, T b, T c, T xmin, T xmax)
{
    return _trunc_1d_rnd<gauss_1d_rnd<T>, gauss_1d_cdf<T>>(
            xmin, xmax, rng, b, c);
}

template<typename T> constexpr T
ggauss_1d_fun(T x, T a, T b, T c, T d)
{
    return a * std::exp(-std::pow(std::abs(x - b) / c, d));
}

// The probability of the generalised Gaussian exp(-(|x - b| / c)^d)
// (normalised) beyond the distance u from b on one side (see
// _symmetric_1d_cdf), Q(1 / d, (u / c)^d) / 2 (see gamma_q)
template<typename T> constexpr T
ggauss_1d_tail(T u, T c, T d)
{
    return gamma_q(1 / d, std::pow(u / c, d)) / 2;
}

template<typename T> constexpr T
ggauss_1d_cdf(T x, T b, T c, T d)
{
    return _symmetric_1d_cdf<ggauss_1d_tail<T>>(x, b, c, d);
}

template<typename T> constexpr T
ggauss_1d_pdf(T x, T b, T c, T d)
{
    T a = d / (2 * c * std::tgamma(1 / d));
    return ggauss_1d_fun(x, a, b, c, d);
}

// An antiderivative of (x - b) times the pdf of ggauss_1d_pdf (see
// _trunc_1d_window): minus its first moment about b beyond the distance
// |x - b| on one side,
// -c Gamma(2 / d) / (2 Gamma(1 / d)) Q(2 / d, (|x - b| / c)^d) (see
// gamma_q)
template<typename T> constexpr T
ggauss_1d_moment(T x, T b, T c, T d)
{
    const T ratio = std::exp(std::lgamma(2 / d) - std::lgamma(1 / d));
    const T q = gamma_q(2 / d, std::pow(std::abs(x - b) / c, d));
    return -c * ratio * q / 2;
}

template<typename T> constexpr T
ggauss_1d_pdf_trunc(T x, T b, T c, T d, T xmin, T xmax)
{
    return _trunc_1d_pdf<ggauss_1d_pdf<T>, ggauss_1d_cdf<T>>(
            xmin, xmax, x, b, c, d);
}

// A random number of the generalised Gaussian: |x - b| / c is a gamma
// random number of shape 1 / d to the power 1 / d, on either side of b
template<typename T> constexpr T
ggauss_1d_rnd(RNG<T>& rng, T b, T c, T d)
{
    const T distance = c * std::pow(gamma_rnd(rng, 1 / d), 1 / d);
    return rng() < T{0.5} ? b - distance : b + distance;
}

template<typename T> constexpr T
ggauss_1d_rnd_trunc(RNG<T>& rng, T b, T c, T d, T xmin, T xmax)
{
    return _trunc_1d_rnd<ggauss_1d_rnd<T>, ggauss_1d_cdf<T>>(
            xmin, xmax, rng, b, c, d);
}

template<typename T> constexpr T
lorentz_1d_fun(T x, T a, T b, T c)
{
    return a * c * c / ((x - b) * (x - b) + c * c);
}

// The probability of lorentz_1d_pdf beyond the distance u from b on one
// side (see _symmetric_1d_cdf), atan(c / u) / pi
template<typename T> constexpr T
lorentz_1d_tail(T u, T c)
{
    return std::atan2(c, u) / PI<T>;
}

template<typename T> constexpr T
lorentz_1d_cdf(T x, T b, T c)
{
    return _symmetric_1d_cdf<lorentz_1d_tail<T>>(x, b, c);
}

template<typename T> constexpr T
lorentz_1d_pdf(T x, T b, T c)
{
    T a = 1 / (PI<T> * c);
    return lorentz_1d_fun(x, a, b, c);
}

// An antiderivative of (x - b) times the pdf of lorentz_1d_pdf: its first
// moment about b below x, up to a constant (see _trunc_1d_window; it has
// none over the whole line, but a truncated one has),
// c log(1 + u^2) / (2 pi) of u = (x - b) / c
template<typename T> constexpr T
lorentz_1d_moment(T x, T b, T c)
{
    const T u = (x - b) / c;
    return c * std::log1p(u * u) / (2 * PI<T>);
}

template<typename T> constexpr T
lorentz_1d_pdf_trunc(T x, T b, T c, T xmin, T xmax)
{
    return _trunc_1d_pdf<lorentz_1d_pdf<T>, lorentz_1d_cdf<T>>(
            xmin, xmax, x, b, c);
}

template<typename T> constexpr T
lorentz_1d_rnd(RNG<T>& rng, T b, T c)
{
    T u = rng() * 2 - T{1};
    return b + c * std::tan(PI<T> * T{0.5} * u);
}

template<typename T> constexpr T
lorentz_1d_rnd_trunc(RNG<T>& rng, T b, T c, T xmin, T xmax)
{
    return _trunc_1d_rnd<lorentz_1d_rnd<T>, lorentz_1d_cdf<T>>(
            xmin, xmax, rng, b, c);
}

template<typename T> constexpr T
moffat_1d_fun(T x, T a, T b, T c, T d)
{
    return a / std::pow(1 + ((x - b) / c) * ((x - b) / c), d);
}

// The probability of the Moffat profile (1 + ((x - b) / c)^2)^-d
// (normalised, for d > 1/2), a Student's t distribution of 2d - 1 degrees
// of freedom, beyond the distance u from b on one side (see
// _symmetric_1d_cdf): with v = u / c, half of I_{1 / (1 + v^2)}(d - 1/2,
// 1/2) = 1 - I_{v^2 / (1 + v^2)}(1/2, d - 1/2), whichever has an argument
// of at most 1/2 (1 - x loses the precision of an x near 1)
template<typename T> constexpr T
moffat_1d_tail(T u, T c, T d)
{
    const T v2 = (u / c) * (u / c);
    const T beyond = v2 > 1
            ? beta_inc(d - T{0.5}, T{0.5}, 1 / (1 + v2))
            : 1 - beta_inc(T{0.5}, d - T{0.5}, v2 / (1 + v2));
    return beyond / 2;
}

template<typename T> constexpr T
moffat_1d_cdf(T x, T b, T c, T d)
{
    return _symmetric_1d_cdf<moffat_1d_tail<T>>(x, b, c, d);
}

template<typename T> constexpr T
moffat_1d_pdf(T x, T b, T c, T d)
{
    T a = std::exp(std::lgamma(d) - std::lgamma(d - T{0.5}))
            / (c * std::sqrt(PI<T>));
    return moffat_1d_fun(x, a, b, c, d);
}

// An antiderivative of (x - b) times the pdf of moffat_1d_pdf (see
// _trunc_1d_window), of u = (x - b) / c and a its pdf at b: for d >= 3/2,
// minus its first moment about b beyond the distance |x - b| on one side,
// -a c^2 (1 + u^2)^(1 - d) / (2 (d - 1)) (at most a c^2 in size, and
// precise far from b, where the moments of stretches are small); for
// d < 3/2, its first moment about b between b and x (for d <= 1, it has
// none over the whole line, but a truncated one has), a c^2
// ((1 + u^2)^(1 - d) - 1) / (2 (1 - d)), and a c^2 log(1 + u^2) / 2 at
// d = 1 (expm1 keeps it precise near there)
template<typename T> constexpr T
moffat_1d_moment(T x, T b, T c, T d)
{
    const T u = (x - b) / c;
    const T log = std::log1p(u * u);
    const T e = 1 - d;
    const T power = d >= T{1.5} ? std::exp(e * log) / e
                  : e == 0 ? log : std::expm1(e * log) / e;
    return moffat_1d_pdf(b, b, c, d) * c * c * power / 2;
}

template<typename T> constexpr T
moffat_1d_pdf_trunc(T x, T b, T c, T d, T xmin, T xmax)
{
    return _trunc_1d_pdf<moffat_1d_pdf<T>, moffat_1d_cdf<T>>(
            xmin, xmax, x, b, c, d);
}

// A random number of the Moffat profile: (x - b) / c is a normal random
// number over the square root of twice a gamma random number of shape
// d - 1/2 (a Student's t random number over the square root of 2d - 1)
template<typename T> constexpr T
moffat_1d_rnd(RNG<T>& rng, T b, T c, T d)
{
    const T z = normal_rnd(rng);
    return b + c * z / std::sqrt(2 * gamma_rnd(rng, d - T{0.5}));
}

template<typename T> constexpr T
moffat_1d_rnd_trunc(RNG<T>& rng, T b, T c, T d, T xmin, T xmax)
{
    return _trunc_1d_rnd<moffat_1d_rnd<T>, moffat_1d_cdf<T>>(
            xmin, xmax, rng, b, c, d);
}

template<typename T> constexpr T
sech2_1d_fun(T x, T a, T b, T c)
{
    const T sech = 1 / std::cosh((x - b) / c);
    return a * sech * sech;
}

// The probability of sech2_1d_pdf beyond the distance u from b on one
// side (see _symmetric_1d_cdf), (1 - tanh(u / c)) / 2, as e / (1 + e) of
// e = exp(-2 u / c)
template<typename T> constexpr T
sech2_1d_tail(T u, T c)
{
    const T e = std::exp(-2 * u / c);
    return e / (1 + e);
}

template<typename T> constexpr T
sech2_1d_cdf(T x, T b, T c)
{
    return _symmetric_1d_cdf<sech2_1d_tail<T>>(x, b, c);
}

template<typename T> constexpr T
sech2_1d_pdf(T x, T b, T c)
{
    T a = 1 / (2 * c);
    return sech2_1d_fun(x, a, b, c);
}

// An antiderivative of (x - b) times the pdf of sech2_1d_pdf: its first
// moment about b below x, up to a constant (see _trunc_1d_window),
// (u tanh(u / c) - c log cosh(u / c)) / 2 of u = x - b, as
// -|u| e / (1 + e) - c log(1 + e) / 2 of e = exp(-2 |u| / c) (with
// neither the large terms that cancel far from b, nor overflow)
template<typename T> constexpr T
sech2_1d_moment(T x, T b, T c)
{
    const T u = std::abs(x - b);
    const T e = std::exp(-2 * u / c);
    return -u * e / (1 + e) - c * std::log1p(e) / 2;
}

template<typename T> constexpr T
sech2_1d_pdf_trunc(T x, T b, T c, T xmin, T xmax)
{
    return _trunc_1d_pdf<sech2_1d_pdf<T>, sech2_1d_cdf<T>>(
            xmin, xmax, x, b, c);
}

template<typename T> constexpr T
sech2_1d_rnd(RNG<T>& rng, T b, T c)
{
    T u = rng() * 2 - T{1};
    return b + c * std::atanh(u);
}

template<typename T> constexpr T
sech2_1d_rnd_trunc(RNG<T>& rng, T b, T c, T xmin, T xmax)
{
    return _trunc_1d_rnd<sech2_1d_rnd<T>, sech2_1d_cdf<T>>(
            xmin, xmax, rng, b, c);
}

} // namespace gbkfit
