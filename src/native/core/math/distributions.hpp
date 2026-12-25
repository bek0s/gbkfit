#pragma once

// Distributions about 0, each symmetric and falling away from there. Each
// is a type of its NPARAMS parameters (a scale, and a shape if any), with:
// - profile(x, peak): its form, of the value peak at 0;
// - pdf(x): its probability density;
// - tail(u): its probability beyond the distance u >= 0 from 0 on one side,
//   precise where it is small;
// - moment(x): an antiderivative of x times its pdf, precise where the
//   moments of stretches are small;
// - sample(rng): a random value;
// - for those of the blobs of a mixture: plane_integral(), the integral over
//   a plane of its profile of a peak of 1 around a point, and
//   plane_radius(rng), a random distance of a point of that density.
// See truncated.hpp for a distribution between two ends.

#include <algorithm>
#include <cmath>

#include "core/compiler.hpp"
#include "core/constants.hpp"
#include "core/math/basics.hpp"
#include "core/math/special.hpp"
#include "core/random.hpp"

namespace gbkfit {

// A distribution from its parameters: param(i) gives that of the index i
template<typename Distribution, typename Param> constexpr Distribution
distribution_of(const Param& param)
{
    if constexpr (Distribution::NPARAMS == 2)
        return {param(0), param(1)};
    else
        return {param(0)};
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

// Uniform from -scale to scale
template<typename T>
struct Uniform
{
    static constexpr int NPARAMS = 1;

    T scale;

    constexpr T
    profile(T x, T peak) const
    {
        return std::abs(x) <= scale ? peak : 0;
    }

    constexpr T
    pdf(T x) const
    {
        return profile(x, 1 / (2 * scale));
    }

    constexpr T
    tail(T u) const
    {
        return std::max(scale - u, T{0}) / (2 * scale);
    }

    // As (x - scale) (x + scale) / (4 scale): x^2 - scale^2 loses the
    // precision of an x near the scale
    constexpr T
    moment(T x) const
    {
        const T u = std::min(std::max(x, -scale), scale);
        return (u - scale) * (u + scale) / (4 * scale);
    }

    constexpr T
    sample(RNG<T>& rng) const
    {
        return -scale + rng() * (2 * scale);
    }
};

// exp(-|x| / scale)
template<typename T>
struct Exponential
{
    static constexpr int NPARAMS = 1;

    T scale;

    constexpr T
    profile(T x, T peak) const
    {
        return peak * std::exp(-std::abs(x) / scale);
    }

    constexpr T
    pdf(T x) const
    {
        return profile(x, 1 / (2 * scale));
    }

    constexpr T
    tail(T u) const
    {
        return std::exp(-u / scale) / 2;
    }

    constexpr T
    moment(T x) const
    {
        const T u = std::abs(x);
        return -(u + scale) * std::exp(-u / scale) / 2;
    }

    // Inverse transform sampling, with u uniform in (-0.5, 0.5)
    constexpr T
    sample(RNG<T>& rng) const
    {
        const T u = rng() - T{0.5};
        return -scale * sign(u) * std::log(1 - 2 * std::abs(u));
    }

    constexpr T
    plane_integral() const
    {
        return 2 * PI<T> * scale * scale;
    }

    constexpr T
    plane_radius(RNG<T>& rng) const
    {
        return -scale * std::log(rng() * rng());
    }
};

// exp(-x^2 / (2 scale^2)); the tail and the moment of a scale of 0 are
// those of a step at 0
template<typename T>
struct Gaussian
{
    static constexpr int NPARAMS = 1;

    T scale;

    constexpr T
    profile(T x, T peak) const
    {
        return peak * std::exp(-x * x / (2 * scale * scale));
    }

    constexpr T
    pdf(T x) const
    {
        return profile(x, 1 / (scale * std::sqrt(2 * PI<T>)));
    }

    constexpr T
    tail(T u) const
    {
        return scale == 0
                ? T{0} : std::erfc(u / (scale * std::sqrt(T{2}))) / 2;
    }

    constexpr T
    moment(T x) const
    {
        return scale == 0 ? T{0} : -scale * scale * pdf(x);
    }

    constexpr T
    sample(RNG<T>& rng) const
    {
        return scale * normal_rnd(rng);
    }

    constexpr T
    plane_integral() const
    {
        return 2 * PI<T> * scale * scale;
    }

    constexpr T
    plane_radius(RNG<T>& rng) const
    {
        return scale * std::sqrt(-2 * std::log(rng()));
    }
};

// A point x of a Gaussian of the given centre and scale, as the mass of
// its tail beyond x: below x if x is below the centre, else above (upper).
// erfc gives these masses with the precision of the type even far in the
// wings, where the cdf is too near 0 or 1 for differences of it to be
// precise (see gauss_mass).
template<typename T>
struct GaussTail
{
    T mass;
    bool upper;
};

template<typename T> constexpr GaussTail<T>
gauss_tail_at(T x, T centre, T scale)
{
    return {Gaussian<T>{scale}.tail(std::abs(x - centre)), x >= centre};
}

// The mass of a Gaussian between two of its points x1 <= x2, given as
// their tails (see gauss_tail_at): a difference of two tails, or one minus
// both, never a difference of two values near 1.
template<typename T> constexpr T
gauss_mass(GaussTail<T> x1, GaussTail<T> x2)
{
    if (x1.upper)
        return x1.mass - x2.mass;
    if (!x2.upper)
        return x2.mass - x1.mass;
    return 1 - x1.mass - x2.mass;
}

// exp(-(|x| / scale)^shape)
template<typename T>
struct GeneralisedGaussian
{
    static constexpr int NPARAMS = 2;

    T scale;
    T shape;

    constexpr T
    profile(T x, T peak) const
    {
        return peak * std::exp(-std::pow(std::abs(x) / scale, shape));
    }

    constexpr T
    pdf(T x) const
    {
        return profile(x, shape / (2 * scale * std::tgamma(1 / shape)));
    }

    // Q(1 / shape, (u / scale)^shape) / 2 (see gamma_q)
    constexpr T
    tail(T u) const
    {
        return gamma_q(1 / shape, std::pow(u / scale, shape)) / 2;
    }

    // -scale Gamma(2 / shape) / (2 Gamma(1 / shape))
    // Q(2 / shape, (|x| / scale)^shape)
    constexpr T
    moment(T x) const
    {
        const T ratio = std::exp(
                std::lgamma(2 / shape) - std::lgamma(1 / shape));
        const T q = gamma_q(
                2 / shape, std::pow(std::abs(x) / scale, shape));
        return -scale * ratio * q / 2;
    }

    // |x| / scale is a gamma random number of shape 1 / shape to the power
    // 1 / shape, on either side of 0
    constexpr T
    sample(RNG<T>& rng) const
    {
        const T distance
                = scale * std::pow(gamma_rnd(rng, 1 / shape), 1 / shape);
        return rng() < T{0.5} ? -distance : distance;
    }

    constexpr T
    plane_integral() const
    {
        return 2 * PI<T> * scale * scale * std::tgamma(2 / shape) / shape;
    }

    constexpr T
    plane_radius(RNG<T>& rng) const
    {
        return scale * std::pow(gamma_rnd(rng, 2 / shape), 1 / shape);
    }
};

// 1 / (1 + (x / scale)^2)
template<typename T>
struct Lorentzian
{
    static constexpr int NPARAMS = 1;

    T scale;

    constexpr T
    profile(T x, T peak) const
    {
        return peak * scale * scale / (x * x + scale * scale);
    }

    constexpr T
    pdf(T x) const
    {
        return profile(x, 1 / (PI<T> * scale));
    }

    constexpr T
    tail(T u) const
    {
        return std::atan2(scale, u) / PI<T>;
    }

    // It has no moment over the whole line, but a truncated one has
    constexpr T
    moment(T x) const
    {
        const T u = x / scale;
        return scale * std::log1p(u * u) / (2 * PI<T>);
    }

    constexpr T
    sample(RNG<T>& rng) const
    {
        const T u = rng() * 2 - T{1};
        return scale * std::tan(PI<T> * T{0.5} * u);
    }
};

// (1 + (x / scale)^2)^-shape, of a shape above 1/2 (above 1 in a plane):
// a Student's t distribution of 2 shape - 1 degrees of freedom
template<typename T>
struct Moffat
{
    static constexpr int NPARAMS = 2;

    T scale;
    T shape;

    constexpr T
    profile(T x, T peak) const
    {
        const T u = x / scale;
        return peak / std::pow(1 + u * u, shape);
    }

    constexpr T
    pdf(T x) const
    {
        return profile(x, pdf_peak());
    }

    // With v = u / scale, half of I_{1 / (1 + v^2)}(shape - 1/2, 1/2)
    // = 1 - I_{v^2 / (1 + v^2)}(1/2, shape - 1/2), whichever has an
    // argument of at most 1/2 (1 - x loses the precision of an x near 1)
    constexpr T
    tail(T u) const
    {
        const T v2 = (u / scale) * (u / scale);
        const T beyond = v2 > 1
                ? beta_inc(shape - T{0.5}, T{0.5}, 1 / (1 + v2))
                : 1 - beta_inc(T{0.5}, shape - T{0.5}, v2 / (1 + v2));
        return beyond / 2;
    }

    // Of u = x / scale and the pdf a at 0: for a shape of 3/2 at the
    // least, a scale^2 (1 + u^2)^(1 - shape) / (2 (1 - shape)); below it,
    // where that is large, a scale^2 ((1 + u^2)^(1 - shape) - 1)
    // / (2 (1 - shape)), and a scale^2 log(1 + u^2) / 2 for a shape of 1
    // (expm1 keeps it precise near there). Up to a shape of 1, it has no
    // moment over the whole line, but a truncated one has.
    constexpr T
    moment(T x) const
    {
        const T u = x / scale;
        const T log = std::log1p(u * u);
        const T e = 1 - shape;
        const T power = shape >= T{1.5} ? std::exp(e * log) / e
                      : e == 0 ? log : std::expm1(e * log) / e;
        return pdf_peak() * scale * scale * power / 2;
    }

    // x / scale is a normal random number over the square root of twice a
    // gamma random number of shape - 1/2 (a Student's t random number over
    // the square root of its degrees of freedom)
    constexpr T
    sample(RNG<T>& rng) const
    {
        const T z = normal_rnd(rng);
        return scale * z / std::sqrt(2 * gamma_rnd(rng, shape - T{0.5}));
    }

    constexpr T
    plane_integral() const
    {
        return PI<T> * scale * scale / (shape - 1);
    }

    constexpr T
    plane_radius(RNG<T>& rng) const
    {
        return scale * std::sqrt(std::pow(rng(), 1 / (1 - shape)) - 1);
    }

private:
    constexpr T
    pdf_peak() const
    {
        return std::exp(std::lgamma(shape) - std::lgamma(shape - T{0.5}))
                / (scale * std::sqrt(PI<T>));
    }
};

// sech(x / scale)^2
template<typename T>
struct Sech2
{
    static constexpr int NPARAMS = 1;

    T scale;

    constexpr T
    profile(T x, T peak) const
    {
        const T sech = 1 / std::cosh(x / scale);
        return peak * sech * sech;
    }

    constexpr T
    pdf(T x) const
    {
        return profile(x, 1 / (2 * scale));
    }

    // (1 - tanh(u / scale)) / 2, as e / (1 + e) of e = exp(-2 u / scale)
    constexpr T
    tail(T u) const
    {
        const T e = std::exp(-2 * u / scale);
        return e / (1 + e);
    }

    // (x tanh(x / scale) - scale log cosh(x / scale)) / 2, without the
    // large terms that cancel far from 0, nor overflow
    constexpr T
    moment(T x) const
    {
        const T u = std::abs(x);
        const T e = std::exp(-2 * u / scale);
        return -u * e / (1 + e) - scale * std::log1p(e) / 2;
    }

    constexpr T
    sample(RNG<T>& rng) const
    {
        const T u = rng() * 2 - T{1};
        return scale * std::atanh(u);
    }
};

// A distribution of a scale and a shape whose functions are out of line on
// a GPU (see GBKFIT_NOINLINE): a rare one of costly functions, which inline
// would slow the kernels that could take it. They take its parameters by
// value: an object would go to them through memory.
template<typename T, typename Distribution>
struct OutOfLine
{
    static constexpr int NPARAMS = Distribution::NPARAMS;
    static_assert(NPARAMS == 2);

    T scale;
    T shape;

    constexpr T
    pdf(T x) const
    {
        return pdf_of(scale, shape, x);
    }

    constexpr T
    tail(T u) const
    {
        return tail_of(scale, shape, u);
    }

    constexpr T
    moment(T x) const
    {
        return moment_of(scale, shape, x);
    }

    constexpr T
    sample(RNG<T>& rng) const
    {
        return Distribution{scale, shape}.sample(rng);
    }

private:
    static GBKFIT_NOINLINE constexpr T
    pdf_of(T scale, T shape, T x)
    {
        return Distribution{scale, shape}.pdf(x);
    }

    static GBKFIT_NOINLINE constexpr T
    tail_of(T scale, T shape, T u)
    {
        return Distribution{scale, shape}.tail(u);
    }

    static GBKFIT_NOINLINE constexpr T
    moment_of(T scale, T shape, T x)
    {
        return Distribution{scale, shape}.moment(x);
    }
};

} // namespace gbkfit
