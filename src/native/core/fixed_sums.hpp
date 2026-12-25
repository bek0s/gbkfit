#pragma once

#include <cmath>

namespace gbkfit {

// Sums in fixed point, whose bits do not depend on the order of their
// terms. Each term is rounded to a whole number of units of 2^-e and
// added as an integer (two's complement, so a term can be negative);
// the sum becomes a float once, at the end (fixed_take). Integer sums
// are exact, so the threads that add to a sum at once, in any order,
// leave the same bits every time. Float sums do not: their rounding
// depends on the order, and fits amplify the difference (their finite
// differences). The records of the orbits add up in fixed point for
// the same reason (see ORBITS_RECORD_UNIT); so do the forces of AMBER's
// GPU code (Le Grand, Goetz & Walker 2013, Comput. Phys. Commun. 184,
// 374).
//
// A sum has one word (64 bits) or two (128: a low word, and a high one
// that takes the carries of the low one). The unit comes from a bound
// on the sum of the absolute values of the terms of each sum (see
// fixed_plane), so that no sum overflows: then one word keeps the sums
// to about 2^-62 of the bound, and two words to 2^-126. A term that is
// not a number or beyond the bound marks the plane bad.
template<typename T>
struct FixedPlane
{
    // The size sums, of their words side by side (low, then high: one
    // cache line for both)
    unsigned long long* words = nullptr;
    long long size = 0;
    bool two = false;
    // 2^e, the number of units in 1, and 2^-e, as two factors each:
    // powers of two that a T holds, which 2^e may not (e.g. for a bound
    // of 1e-30 in float32). Scaling by them is exact.
    T scale[2] = {1, 1};
    T unscale[2] = {1, 1};
    // Set to 1 by a term that is not a number or out of range
    int* bad = nullptr;
};

// The plane of the size sums of the given words, of one word or two, and
// of terms that add up to at most bound in absolute value: of the
// largest unit that keeps every sum within 2^62 (one word) or 2^126 (two
// words) units, half the range of the words, which leaves room for the
// rounding of the terms
template<typename T> FixedPlane<T>
fixed_plane(
        unsigned long long* words, long long size, bool two, double bound,
        int* bad)
{
    const int e = bound > 0
            ? int(std::floor(std::log2((two ? 0x1p126 : 0x1p62) / bound)))
            : 0;
    FixedPlane<T> p;
    p.words = words;
    p.size = size;
    p.two = two;
    p.scale[0] = T(std::ldexp(1.0, e / 2));
    p.scale[1] = T(std::ldexp(1.0, e - e / 2));
    p.unscale[0] = T(std::ldexp(1.0, -(e / 2)));
    p.unscale[1] = T(std::ldexp(1.0, -(e - e / 2)));
    p.bad = bad;
    return p;
}

// Add a term to the sum idx of a plane, by AtomicAddWordT: an atomic add
// of a word that returns the old value of the word (for the carry of the
// low word of two)
template<auto AtomicAddWordT, typename T> constexpr void
fixed_add(const FixedPlane<T>& p, long long idx, T term)
{
    // (the rounding to a whole number of units is the only one)
    const T q = std::rint(term * p.scale[0] * p.scale[1]);
    if (!(std::abs(q) < (p.two ? T(0x1p126) : T(0x1p62)))) {
        *p.bad = 1;
        return;
    }
    if (!p.two) {
        AtomicAddWordT(
                &p.words[idx],
                static_cast<unsigned long long>(static_cast<long long>(q)));
        return;
    }
    // |q| = h 2^63 + l (exact: each keeps some of the bits of |q|; the
    // conversions truncate, and as signed ones they are a third faster
    // on a CPU than unsigned ones), its low and high words, then those
    // of q in two's complement (in integers: the low word of a small
    // negative q is near 2^64, which a float cannot hold)
    const T m = std::abs(q);
    const long long h = static_cast<long long>(m * T(0x1p-63));
    const long long l = static_cast<long long>(m - T(h) * T(0x1p63));
    unsigned long long lo = static_cast<unsigned long long>(l)
            | static_cast<unsigned long long>(h) << 63;
    unsigned long long hi = static_cast<unsigned long long>(h) >> 1;
    if (q < 0) {
        lo = ~lo + 1;
        hi = ~hi + (lo == 0 ? 1 : 0);
    }
    const unsigned long long old = AtomicAddWordT(&p.words[2 * idx], lo);
    const unsigned long long carry = old + lo < old ? 1 : 0;
    const unsigned long long increment = hi + carry;
    if (increment != 0)
        AtomicAddWordT(&p.words[2 * idx + 1], increment);
}

// The largest factor of a weighted term (see fixed_add_weighted)
inline constexpr double FIXED_FACTOR_MAX = 0x1p41;

// Add the term weight times factor to the sum idx of a plane whose bound
// is that of the absolute weights times FIXED_FACTOR_MAX. A factor
// beyond it marks the plane bad: its terms could be in range while
// their sum is not.
template<auto AtomicAddWordT, typename T> constexpr void
fixed_add_weighted(
        const FixedPlane<T>& p, long long idx, T weight, T factor)
{
    if (!(std::abs(factor) <= T(FIXED_FACTOR_MAX))) {
        *p.bad = 1;
        return;
    }
    fixed_add<AtomicAddWordT>(p, idx, weight * factor);
}

// Whether the sum idx of a plane is 0
template<typename T> constexpr bool
fixed_is_zero(const FixedPlane<T>& p, long long idx)
{
    return p.two ? (p.words[2 * idx] | p.words[2 * idx + 1]) == 0
                 : p.words[idx] == 0;
}

// Return the sum idx of a plane, as a T, and set it back to 0 for the
// next sums; NaN if the plane is bad
template<typename T> constexpr T
fixed_take(const FixedPlane<T>& p, long long idx)
{
    T value;
    if (!p.two) {
        value = T(static_cast<long long>(p.words[idx]));
        p.words[idx] = 0;
    } else {
        // (of the magnitude: the low word of a small negative sum is
        // near 2^64, which would cancel the high word in a float)
        unsigned long long lo = p.words[2 * idx];
        unsigned long long hi = p.words[2 * idx + 1];
        const bool negative = static_cast<long long>(hi) < 0;
        if (negative) {
            lo = ~lo + 1;
            hi = ~hi + (lo == 0 ? 1 : 0);
        }
        value = T(hi) * T(0x1p64) + T(lo);
        value = negative ? -value : value;
        p.words[2 * idx] = 0;
        p.words[2 * idx + 1] = 0;
    }
    return *p.bad ? T(NAN) : value * p.unscale[0] * p.unscale[1];
}

// Add the sum idx of a plane to out[idx], and set the sum back to 0 for
// the next sums (see fixed_take). (Most sums of a large output are often
// 0, e.g. off a disk: they take a read and no writes, which makes a pass
// over them five times faster on a GPU.)
template<typename T> constexpr void
fixed_merge(const FixedPlane<T>& p, long long idx, T* out)
{
    if (!fixed_is_zero(p, idx) || *p.bad)
        out[idx] += fixed_take<T>(p, idx);
}

} // namespace gbkfit
