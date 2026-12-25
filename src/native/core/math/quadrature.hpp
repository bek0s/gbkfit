#pragma once

// Integrals, and their inverse

#include <cmath>
#include <limits>

namespace gbkfit {

// The nodes of the Gauss-Legendre rule of 8 nodes over [a, b] (see
// gauss_legendre_8) in pairs, from the middle out: fn(x0, x1, weight) of
// each pair x0 < x1, of the weight of each over [-1, 1]
template<typename T, typename F> constexpr void
gauss_legendre_8_pairs(T a, T b, const F& fn)
{
    // (the nodes over [-1, 1], +-x[i])
    const T x[4] = {
        T(0.1834346424956498), T(0.5255324099163290),
        T(0.7966664774136267), T(0.9602898564975363)};
    const T w[4] = {
        T(0.3626837833783620), T(0.3137066458778873),
        T(0.2223810344533745), T(0.1012285362903763)};
    const T mid = (a + b) / 2;
    const T half = (b - a) / 2;
    for (int i = 0; i < 4; ++i)
        fn(mid - half * x[i], mid + half * x[i], w[i]);
}

// The integral of f over [a, b] by the Gauss-Legendre rule of 8 nodes
// (exact for polynomials of degree 15 or less)
template<typename T, typename F> constexpr T
gauss_legendre_8(T a, T b, const F& f)
{
    T sum = 0;
    gauss_legendre_8_pairs(a, b, [&](T x0, T x1, T weight) {
        sum += weight * (f(x0) + f(x1));
    });
    return (b - a) / 2 * sum;
}

// The point x of [a, b] where the integral of a density f >= 0 from a
// (by gauss_legendre_8) is target, of 0 <= target <= mass, its integral
// over [a, b]. By Newton's method, from the point of the density linear
// between f(a) and f(b), and by bisection where a step leaves the
// bracket of the point: until the steps are at the rounding of x, so
// that x moves continuously with target and f (for inverse transform
// sampling).
template<typename T, typename F> constexpr T
invert_integral(T a, T b, T mass, T target, const F& f)
{
    const T eps = std::numeric_limits<T>::epsilon();
    const T width = b - a;
    const T q = mass > 0 ? target / mass : T(0.5);
    const T fa = f(a);
    const T fb = f(b);
    const T root = fa + std::sqrt((1 - q) * fa * fa + q * fb * fb);
    T x = a + (root > 0 ? q * (fa + fb) / root : q) * width;
    T lo = a;
    T hi = b;
    for (int i = 0; i < 100; ++i) {
        const T excess = gauss_legendre_8(a, x, f) - target;
        (excess > 0 ? hi : lo) = x;
        const T next = x - excess / f(x);
        if (next >= lo && next <= hi) {
            // (the steps fall quadratically: one of sqrt(eps) of the
            // width leaves x at its rounding)
            const bool done = std::abs(next - x) <= std::sqrt(eps) * width;
            x = next;
            if (done)
                break;
        } else {
            x = (lo + hi) / 2;
            if (hi - lo <= 4 * eps * width)
                break;
        }
    }
    return x;
}

} // namespace gbkfit
