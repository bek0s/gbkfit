#pragma once

// Special functions

#include <cmath>

#include "core/constants.hpp"

namespace gbkfit {

// The log of the normal cdf, log Phi(z), precise over its whole range (in
// double precision): from its upper tail above 0, and from the
// asymptotic series of its lower tail where erfc underflows
constexpr double
log_ndtr(double z)
{
    const double root2 = std::sqrt(2.0);
    if (z > 0)
        return std::log1p(-0.5 * std::erfc(z / root2));
    if (z > -30)
        return std::log(0.5 * std::erfc(-z / root2));
    const double z2 = z * z;
    return -0.5 * z2 - std::log(-z) - 0.5 * std::log(2 * PI<double>)
            + std::log1p(-1 / z2 + 3 / (z2 * z2));
}

// The regularised upper incomplete gamma function Q(a, x) = 1 - P(a, x),
// for a > 0 and x >= 0: by the series of P for x < a + 1, and otherwise
// by its continued fraction (modified Lentz), precise where it is small
template<typename T> constexpr T
gamma_q(T a, T x)
{
    constexpr int MAX_TERMS = 500;
    constexpr T EPS = sizeof(T) == sizeof(float) ? T{1.2e-7} : T{2.3e-16};
    constexpr T TINY = T{1e-30};
    if (x <= 0)
        return 1;
    const T scale = std::exp(-x + a * std::log(x) - std::lgamma(a));
    if (x < a + 1)
    {
        T ap = a;
        T term = 1 / a;
        T sum = term;
        for (int n = 0; n < MAX_TERMS; ++n)
        {
            ap += 1;
            term *= x / ap;
            sum += term;
            if (std::abs(term) < std::abs(sum) * EPS)
                break;
        }
        return 1 - sum * scale;
    }
    T b = x + 1 - a;
    T c = 1 / TINY;
    T d = 1 / b;
    T h = d;
    for (int i = 1; i < MAX_TERMS; ++i)
    {
        const T an = -i * (i - a);
        b += 2;
        d = an * d + b;
        d = std::abs(d) < TINY ? TINY : d;
        c = b + an / c;
        c = std::abs(c) < TINY ? TINY : c;
        d = 1 / d;
        const T delta = d * c;
        h *= delta;
        if (std::abs(delta - 1) < EPS)
            break;
    }
    return scale * h;
}

// The regularised incomplete beta function I_x(a, b), for a, b > 0 and
// 0 <= x <= 1: by its continued fraction (modified Lentz), for
// x < (a + 1) / (a + b + 2), and otherwise by 1 - I_{1 - x}(b, a)
template<typename T> constexpr T
beta_inc(T a, T b, T x)
{
    constexpr int MAX_TERMS = 500;
    constexpr T EPS = sizeof(T) == sizeof(float) ? T{1.2e-7} : T{2.3e-16};
    constexpr T TINY = T{1e-30};
    if (x <= 0)
        return 0;
    if (x >= 1)
        return 1;
    const bool swap = x > (a + 1) / (a + b + 2);
    if (swap)
    {
        const T a_ = a;
        a = b;
        b = a_;
        x = 1 - x;
    }
    const T scale = std::exp(
            std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b)
            + a * std::log(x) + b * std::log1p(-x)) / a;
    T c = 1;
    T d = 1 - (a + b) * x / (a + 1);
    d = std::abs(d) < TINY ? TINY : d;
    d = 1 / d;
    T h = d;
    for (int m = 1; m < MAX_TERMS; ++m)
    {
        // The even and the odd step of the fraction
        const T even = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m));
        d = 1 + even * d;
        d = std::abs(d) < TINY ? TINY : d;
        c = 1 + even / c;
        c = std::abs(c) < TINY ? TINY : c;
        d = 1 / d;
        h *= d * c;
        const T odd =
                -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1));
        d = 1 + odd * d;
        d = std::abs(d) < TINY ? TINY : d;
        c = 1 + odd / c;
        c = std::abs(c) < TINY ? TINY : c;
        d = 1 / d;
        const T delta = d * c;
        h *= delta;
        if (std::abs(delta - 1) < EPS)
            break;
    }
    return swap ? 1 - scale * h : scale * h;
}

} // namespace gbkfit
