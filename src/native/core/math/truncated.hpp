#pragma once

// The distributions of distributions.hpp between two ends, and their
// windows (see Window1d)

#include <algorithm>
#include <cmath>
#include <limits>

#include "core/math/quadrature.hpp"
#include "core/random.hpp"

namespace gbkfit {

// The least share of a distribution that a truncation keeps (see
// _trunc_1d_pdf)
template<typename T>
constexpr T TRUNC_MASS_MIN = T{1e-3};

// A distribution truncated to [xmin, xmax] and renormalised there; one
// whose range holds less than TRUNC_MASS_MIN of it is none (e.g. a
// vertical profile far wider than the heights it is truncated to): its
// density is 0, and its random numbers are NaN
template<auto PDF, auto CDF, typename T, typename ...Ts> constexpr T
_trunc_1d_pdf(T xmin, T xmax, T x, Ts ...args)
{
    const T mass = CDF(xmax, args...) - CDF(xmin, args...);
    return x >= xmin && x <= xmax && mass >= TRUNC_MASS_MIN<T>
            ? PDF(x, args...) / mass
            : 0;
}

// The CDF of a distribution symmetric about b, of TAIL(u, args...), its
// probability beyond the distance u >= 0 from b on one side: precise
// below b, where it is TAIL (1 - TAIL is not, where TAIL is small)
template<auto TAIL, typename T, typename ...Ts> constexpr T
_symmetric_1d_cdf(T x, T b, Ts ...args)
{
    return x < b ? TAIL(b - x, args...) : 1 - TAIL(x - b, args...);
}

// A distribution over an interval [x - w, x + w] (see _trunc_1d_window):
// its mean there, and the offset of its centroid there from x
template<typename T>
struct Window1d
{
    T mean = 0;
    T offset = 0;
};

// The factor by which the pdf of a distribution changes over a stretch of
// an interval at or above which _window_1d takes the probability there
// from the tails of the distribution, not by integrating its pdf
template<typename T>
constexpr T WINDOW_TAIL_RATIO = T{4};

// A distribution of the centre b, symmetric about b and monotonic on each
// side, of the probability mass within [xmin, xmax] (none beyond), over the
// interval [x - w, x + w] (w > 0): its mean there (its probability there
// over the width of the interval), and the offset of its centroid there
// from x (its first moment about x there over its probability; kept within
// the interval, which it leaves only by rounding, where the probability
// there is tiny).
//
// Each stretch of the interval on one side of b and within [xmin, xmax],
// from x + u0 to x + u1, adds its probability and its first moment about x
// to share and moment, by one of two functions of (u0, u1, share, moment):
// - flat, where the pdf, pdf(u) at x + u, changes by less than
//   WINDOW_TAIL_RATIO over it: from its integral, at the distances from x.
//   That is precise to the rounding of floats, as differences of the CDF
//   are not there (they keep only the digits in which the CDF at the two
//   ends differs, and the moment about x fewer still).
// - steep, elsewhere: from the tails beyond the ends of the stretch. That
//   is precise there, as its probability is no small part of the tail
//   beyond its nearer end.
//
// An interval whose densest point, the nearest to b, has a pdf below the
// rounding of the pdf at b (machine epsilon times it) is dark, of the mean
// 0: the light of a layer there is below the rounding of that of its
// densest part (most voxels of a thick disk, which then write nothing).
template<typename T, typename P, typename F, typename S>
constexpr Window1d<T>
_window_1d(
        T xmin, T xmax, T x, T w, T b, T mass,
        const P& pdf, const F& flat, const S& steep)
{
    Window1d<T> window;
    const T lo = std::max(-w, xmin - x);
    const T hi = std::min(w, xmax - x);
    if (!(hi > lo))
        return window;
    const T centre = b - x;
    const T densest = std::min(std::max(centre, lo), hi);
    if (pdf(densest) < std::numeric_limits<T>::epsilon() * pdf(centre))
        return window;
    T share = 0, moment = 0;
    const auto stretch = [&](T u0, T u1) {
        const T f0 = pdf(u0), f1 = pdf(u1);
        if (std::max(f0, f1) < WINDOW_TAIL_RATIO<T> * std::min(f0, f1))
            flat(u0, u1, share, moment);
        else
            steep(u0, u1, share, moment);
    };
    // Each side of b in a loop with one call: a kernel holds a copy of the
    // code of each call
    T u0 = lo;
    for (int side = lo < centre && centre < hi ? 0 : 1; side < 2; ++side)
    {
        const T u1 = side == 0 ? centre : hi;
        stretch(u0, u1);
        u0 = u1;
    }
    window.mean = share / mass / (2 * w);
    if (share > 0)
        window.offset = std::min(std::max(moment / share, lo), hi);
    return window;
}

// A distribution of the centre b truncated to [xmin, xmax] (see
// _trunc_1d_pdf), symmetric about b and monotonic on each side, over the
// interval [x - w, x + w] (see _window_1d), exact whatever the width (e.g.
// of a profile far narrower than the interval). Of a stretch over which
// its pdf changes little, by the Gauss-Legendre rule of 8 nodes of its pdf
// (see gauss_legendre_8_pairs): to the rounding of floats, of a pdf smooth
// there (that of a generalised Gaussian of a shape under 1 has a cusp at
// b: to about 1e-4 of a stretch from there). Of another, from TAIL, its
// probability beyond a distance from b on one side (see
// _symmetric_1d_cdf), and MOMENT, an antiderivative of (x - b) times its
// pdf, each precise in its tails. For w = 0, its pdf at x and no offset.
template<auto PDF, auto TAIL, auto MOMENT, typename T, typename ...Ts>
constexpr Window1d<T>
_trunc_1d_window(T xmin, T xmax, T x, T w, T b, Ts ...args)
{
    Window1d<T> window;
    const T mass = _symmetric_1d_cdf<TAIL>(xmax, b, args...)
            - _symmetric_1d_cdf<TAIL>(xmin, b, args...);
    if (!(mass >= TRUNC_MASS_MIN<T>))
        return window;
    if (!(w > 0)) {
        if (x >= xmin && x <= xmax)
            window.mean = PDF(x, b, args...) / mass;
        return window;
    }
    const auto pdf = [&](T u) { return PDF(x + u, b, args...); };
    const auto flat = [&](T u0, T u1, T& share, T& moment) {
        T sum = 0, sum_u = 0;
        gauss_legendre_8_pairs(u0, u1, [&](T v0, T v1, T weight) {
            const T f0 = pdf(v0), f1 = pdf(v1);
            sum += weight * (f0 + f1);
            sum_u += weight * (v0 * f0 + v1 * f1);
        });
        share += (u1 - u0) / 2 * sum;
        moment += (u1 - u0) / 2 * sum_u;
    };
    const auto steep = [&](T u0, T u1, T& share, T& moment) {
        const T p = std::abs(TAIL(std::abs(x + u0 - b), args...)
                             - TAIL(std::abs(x + u1 - b), args...));
        share += p;
        moment += MOMENT(x + u1, b, args...) - MOMENT(x + u0, b, args...)
                - (x - b) * p;
    };
    return _window_1d(xmin, xmax, x, w, b, mass, pdf, flat, steep);
}

template<auto FUN, auto CDF, typename T, typename ...Ts> constexpr T
_trunc_1d_rnd(T xmin, T xmax, RNG<T>& rng, Ts ...args)
{
    if (!(CDF(xmax, args...) - CDF(xmin, args...) >= TRUNC_MASS_MIN<T>))
        return NAN;
    // Rejection sampling: draw until the value is within the range (at
    // most 1 / TRUNC_MASS_MIN draws on average)
    T x = 0;
    do {
        x = FUN(rng, args...);
    } while (x < xmin || x > xmax);
    return x;
}

} // namespace gbkfit
