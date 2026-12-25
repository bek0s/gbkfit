#pragma once

// The distributions of distributions.hpp between two ends, and the windows
// of distributions (see Window1d)

#include <algorithm>
#include <cmath>
#include <limits>

#include "core/math/quadrature.hpp"
#include "core/random.hpp"

namespace gbkfit {

// The least share of a distribution that a truncation keeps (see
// Truncated)
template<typename T>
constexpr T TRUNC_MASS_MIN = T{1e-3};

// A distribution over an interval [x - w, x + w] (see symmetric_window):
// its mean there, and the offset of its centroid there from x
template<typename T>
struct Window1d
{
    T mean = 0;
    T offset = 0;
};

// The factor by which the pdf of a distribution changes over a stretch of
// an interval at or above which symmetric_window takes the probability
// there from the tails of the distribution, not by integrating its pdf
template<typename T>
constexpr T WINDOW_TAIL_RATIO = T{4};

// A distribution symmetric about 0 and monotonic on each side, of the
// probability mass within [-end, end] (none beyond), over the interval
// [x - w, x + w] (w > 0): its mean there (its probability there over the
// width of the interval), and the offset of its centroid there from x (its
// first moment about x there over its probability; kept within the
// interval, which it leaves only by rounding, where the probability there
// is tiny).
//
// Each stretch of the interval on one side of 0 and within [-end, end],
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
// An interval whose densest point, the nearest to 0, has a pdf below the
// rounding of the pdf at 0 (machine epsilon times it) is dark, of the mean
// 0: the light of a layer there is below the rounding of that of its
// densest part (most voxels of a thick disk, which then write nothing).
template<typename T, typename P, typename F, typename S>
constexpr Window1d<T>
symmetric_window(
        T end, T x, T w, T mass, const P& pdf, const F& flat, const S& steep)
{
    Window1d<T> window;
    const T lo = std::max(-w, -end - x);
    const T hi = std::min(w, end - x);
    if (!(hi > lo))
        return window;
    const T centre = -x;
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
    if (lo < centre && centre < hi) {
        stretch(lo, centre);
        stretch(centre, hi);
    } else {
        stretch(lo, hi);
    }
    window.mean = share / mass / (2 * w);
    if (share > 0)
        window.offset = std::min(std::max(moment / share, lo), hi);
    return window;
}

// A distribution of distributions.hpp (whole) truncated to [-end, end] and
// renormalised there. One whose range holds less than TRUNC_MASS_MIN of it
// is none (e.g. a vertical profile far wider than the heights it is
// truncated to): its density is 0, and its random numbers are NaN.
template<typename T, typename Distribution>
struct Truncated
{
    Distribution whole;
    T end;

    constexpr T
    pdf(T x) const
    {
        const T mass = whole_mass();
        return std::abs(x) <= end && mass >= TRUNC_MASS_MIN<T>
                ? whole.pdf(x) / mass : 0;
    }

    // Over the interval [x - w, x + w] (see symmetric_window), exact
    // whatever the width (e.g. of a profile far narrower than the
    // interval). Of a stretch over which its pdf changes little, by the
    // Gauss-Legendre rule of 8 nodes of its pdf (see
    // gauss_legendre_8_pairs): to the rounding of floats, of a pdf smooth
    // there (that of a generalised Gaussian of a shape under 1 has a cusp
    // at 0: to about 1e-4 of a stretch from there). Of another, from its
    // tails and its moment. For w = 0, its pdf at x and no offset.
    constexpr Window1d<T>
    window(T x, T w) const
    {
        Window1d<T> window;
        const T mass = whole_mass();
        if (!(mass >= TRUNC_MASS_MIN<T>))
            return window;
        if (!(w > 0)) {
            if (std::abs(x) <= end)
                window.mean = whole.pdf(x) / mass;
            return window;
        }
        const auto pdf = [&](T u) { return whole.pdf(x + u); };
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
            const T p = std::abs(whole.tail(std::abs(x + u0))
                                 - whole.tail(std::abs(x + u1)));
            share += p;
            moment += whole.moment(x + u1) - whole.moment(x + u0) - x * p;
        };
        return symmetric_window(end, x, w, mass, pdf, flat, steep);
    }

    // Rejection sampling: draw until the value is within the range (at
    // most 1 / TRUNC_MASS_MIN draws on average)
    constexpr T
    sample(RNG<T>& rng) const
    {
        if (!(whole_mass() >= TRUNC_MASS_MIN<T>))
            return NAN;
        T x = 0;
        do {
            x = whole.sample(rng);
        } while (std::abs(x) > end);
        return x;
    }

private:
    // The probability of the whole distribution within the range
    constexpr T
    whole_mass() const
    {
        const T tail = whole.tail(end);
        return 1 - tail - tail;
    }
};

} // namespace gbkfit
