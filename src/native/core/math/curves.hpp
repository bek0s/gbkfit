#pragma once

// Curves of the radius that fall by a formula of several scales, as the
// light of galaxies does: the same as gbkfit.math.curves, which has their
// formulas. Each is a type of its parameters, with:
// - profile(r, a): the curve times a, its amplitude;
// - log_slope(r): d ln(curve) / dr.

#include <algorithm>
#include <cmath>

#include "core/math/basics.hpp"

namespace gbkfit {

// ln(1 + exp(x)), without overflow
template<typename T> constexpr T
softplus(T x)
{
    return std::max(x, T{0}) + std::log1p(std::exp(-std::abs(x)));
}

// 1 / (1 + exp(-x))
template<typename T> constexpr T
expit(T x)
{
    return 1 / (1 + std::exp(-x));
}

// An exponential of the scale s1 that goes over to one of the scale s2 at
// the radius rb, over the width w: a is its value at the centre
template<typename T>
struct BrokenExponential
{
    T s1;
    T s2;
    T rb;
    T w;

    constexpr explicit
    BrokenExponential(const T* params)
        : s1(params[0]), s2(params[1]), rb(params[2]), w(params[3]) {}

    constexpr T
    profile(T r, T a) const
    {
        const T change = 1 / s1 - 1 / s2;
        return a * std::exp(-r / s1 + w * change
                * (softplus((r - rb) / w) - softplus(-rb / w)));
    }

    constexpr T
    log_slope(T r) const
    {
        return (1 / s1 - 1 / s2) * expit((r - rb) / w) - 1 / s1;
    }
};

// A Sersic profile of the effective radius re and the index n outside the
// radius rb, and r^-g inside it, with a change as sharp as b: a is its
// value at rb
template<typename T>
struct CoreSersic
{
    T re;
    T n;
    T rb;
    T g;
    T b;

    constexpr explicit
    CoreSersic(const T* params)
        : re(params[0]), n(params[1]), rb(params[2]), g(params[3]),
          b(params[4]) {}

    constexpr T
    profile(T r, T a) const
    {
        const T inner = log_radius(r);
        const T outer = softplus(b * inner) / b;
        const T at_break = T(0.693147180559945309) / b;
        // (at rb, outer is ln(2) / b)
        return a * std::exp(g * (outer - inner - at_break) - exponent()
                * (std::exp(outer / n) - std::exp(at_break / n)));
    }

    constexpr T
    log_slope(T r) const
    {
        const T inner = log_radius(r);
        const T outer = softplus(b * inner) / b;
        const T outside = expit(b * inner);
        return (g * (outside - 1)
                - exponent() / n * std::exp(outer / n) * outside) / r;
    }

private:
    // ln(r / rb), as at 1e-6 within that: the curve stays as it is there
    constexpr T
    log_radius(T r) const
    {
        return std::log(std::max(r / rb, T(1e-6)));
    }

    // The exponent of the Sersic profile at rb, b_n (rb / re)^(1 / n), of
    // b_n by its series in 1 / n (Ciotti and Bertin 1999, A&A 352, 447:
    // to 3e-4 at n = 0.5, 4e-5 at n = 1 and 6e-7 from n = 4)
    constexpr T
    exponent() const
    {
        const T i = 1 / n;
        const T bn = 2 * n - T(1) / 3 + i * (T(4) / 405
                + i * (T(46) / 25515 + i * (T(131) / 1148175
                - i * T(2194697.0 / 30690717750.0))));
        return bn * std::exp(std::log(rb / re) / n);
    }
};

// A Ferrers profile, which ends at the radius rout, as (1 - (r /
// rout)^2)^b: a is its value at the centre
template<typename T>
struct Ferrers
{
    T rout;
    T b;

    constexpr explicit
    Ferrers(const T* params)
        : rout(params[0]), b(params[1]) {}

    constexpr T
    profile(T r, T a) const
    {
        const T x = r / rout;
        return x >= 1 ? T{0} : a * std::pow(1 - x * x, b);
    }

    // (0 beyond its end, where it is 0)
    constexpr T
    log_slope(T r) const
    {
        return r >= rout ? T{0} : -2 * b * r / (rout * rout - r * r);
    }
};

} // namespace gbkfit
