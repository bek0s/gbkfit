#pragma once

// A light profile, as the smooth components of one evaluate it: spheroids
// and bars, which lay it out in their shapes

#include <algorithm>
#include <cmath>

#include "core/constants.hpp"

namespace gbkfit {

// A light profile. Plain data, so that it can be passed by value to a cuda
// kernel.
template<typename T>
struct LightProfileArgs
{
    // The radius (arcsec) of the sphere around the centre that holds the
    // density (see gmodel_profile_density)
    T rmax = 0;

    // The density: the sum of nterms terms, term k of the amplitude a,
    // the scale s and the axis ratio q in terms[3k], terms[3k + 1] and
    // terms[3k + 2] (its height over its width): a f(m / s), m^2 = R^2 +
    // z^2 / q^2, of the radius R in the plane of the component (the
    // distance from the axis of a spheroid) and the height z. f(u) =
    // exp(T(ln u) - c u^p), with c and p in function[0] and function[1],
    // and T the table (see table), or 0 without one: e.g. a Gaussian,
    // exp(-u^2 / 2), of c = 1/2 and p = 2.
    int nterms = 0;
    const T* terms = nullptr;
    const T* function = nullptr;

    // The table T (optional): at ln u = table_range[0] + i *
    // table_range[1] for i in [0, ntable), linear in between; below its
    // first point, along the slope table_range[2] (a power law of u), and
    // beyond its last one, -infinity (f is 0). Its projection takes it only
    // with projected_table (see gmodel_profile_surface_density).
    bool projected_table = false;
    int ntable = 0;
    const T* table = nullptr;
    const T* table_range = nullptr;

    // Or the exponent e of terms that end (optional, one value; with it,
    // the function is not used): f(u) = (1 - u^2)^e within u = 1, and 0
    // beyond it
    const T* edge = nullptr;

    // Or its pieces (optional; with them, its one term is of the scale 1,
    // and its function is not used): the face-on surface density S(R) of
    // a sphere in npieces pieces, piece k from the radius pieces[6k] to
    // pieces[6k + 1] (from 0, one after the other), on which S is the
    // cubic pieces[6k + 2] t^3 + pieces[6k + 3] t^2 + pieces[6k + 4] t +
    // pieces[6k + 5] of t = R - pieces[6k], and 0 beyond the last piece.
    // f is then the density of the sphere, the exact Abel deprojection of
    // S (see gmodel_profile_pieces_density), and seen on the sky, S
    int npieces = 0;
    const T* pieces = nullptr;
};

// Below the first point of its table, the table of a profile follows its
// slope down to PROFILE_TABLE_DEPTH below it in ln u, and stays there (at
// the centre, u = 0).
template<typename T> constexpr T PROFILE_TABLE_DEPTH = 14;

// The table T of a light profile at ln u (see LightProfileArgs::table):
// -infinity beyond its last point
template<typename T> constexpr T
gmodel_profile_table(T lnu, const LightProfileArgs<T>& a)
{
    const T zero = a.table_range[0];
    const T step = a.table_range[1];
    const T slope = a.table_range[2];
    // (the position in the table, in points; NaN for a u of NaN, which
    // the density then is)
    const T p = (lnu - zero) / step;
    if (!(p >= 0))
        return a.table[0] + slope * std::max(
                p * step, -PROFILE_TABLE_DEPTH<T>);
    if (p >= a.ntable - 1)
        return p == a.ntable - 1 ? a.table[a.ntable - 1] : -T(INFINITY);
    const int i = int(p);
    const T t = p - i;
    return a.table[i] + t * (a.table[i + 1] - a.table[i]);
}

// The function f of the terms of a light profile at u (see
// LightProfileArgs::function and LightProfileArgs::edge), with its table or
// without one (T = 0)
template<typename T> constexpr T
gmodel_profile_function(T u, bool table, const LightProfileArgs<T>& a)
{
    if (a.edge)
        return u >= 1 ? T{0} : std::pow(1 - u * u, a.edge[0]);
    const T c = a.function[0];
    const T p = a.function[1];
    // (a Gaussian without logarithms; else ln u once, for T and u^p)
    if (!table && p == 2)
        return std::exp(-c * u * u);
    const T lnu = std::log(u);
    const T t = table ? gmodel_profile_table(lnu, a) : T{0};
    return std::exp(t - c * std::exp(p * lnu));
}

// The density of the sphere of the pieces of a light profile (see
// LightProfileArgs::pieces) at the radius r: the exact Abel deprojection of
// their surface density S, -1/pi int_r^inf S'(R) / sqrt(R^2 - r^2) dR, the
// sum over the pieces beyond r of alpha K0 + beta K1 + gamma K2 between
// max(lo, r) and hi, S' = alpha + beta R + gamma R^2 on the piece, and K_n
// the antiderivative of R^n / sqrt(R^2 - r^2) (K0 = acosh(R / r), K1 =
// sqrt(R^2 - r^2), K2 = R K1 / 2 + r^2 K0 / 2; see
// mass._nodewise.NodewiseSigma): infinite at r = 0 where S falls there
template<typename T> constexpr T
gmodel_profile_pieces_density(T r, const LightProfileArgs<T>& a)
{
    const T r2 = r * r;
    T sum = 0;
    for (int k = 0; k < a.npieces; ++k)
    {
        const T* piece = a.pieces + 6 * k;
        const T lo = piece[0];
        const T hi = piece[1];
        if (hi <= r)
            continue;
        // (S' = c1 + 2 c2 t + 3 c3 t^2 of t = R - lo, a quadratic of R)
        const T c3 = piece[2];
        const T c2 = piece[3];
        const T c1 = piece[4];
        const T gamma = 3 * c3;
        const T beta = 2 * c2 - 6 * c3 * lo;
        const T alpha = c1 + lo * (3 * c3 * lo - 2 * c2);
        const T l = std::max(lo, r);
        const T sh = std::sqrt(std::max(hi * hi - r2, T{0}));
        const T sl = std::sqrt(std::max(l * l - r2, T{0}));
        const T k0 = std::log((hi + sh) / (l + sl));
        const T k1 = sh - sl;
        const T k2 = (hi * sh - l * sl) / 2 + r2 * k0 / 2;
        sum += (alpha != 0 ? alpha * k0 : T{0}) + beta * k1 + gamma * k2;
    }
    return -sum / PI<T>;
}

// The surface density S of the pieces of a light profile (see
// LightProfileArgs::pieces) at the radius R (from 0)
template<typename T> constexpr T
gmodel_profile_pieces_surface_density(T R, const LightProfileArgs<T>& a)
{
    for (int k = 0; k < a.npieces; ++k)
    {
        const T* piece = a.pieces + 6 * k;
        if (R < piece[1])
        {
            const T t = R - piece[0];
            return ((piece[2] * t + piece[3]) * t + piece[4]) * t + piece[5];
        }
    }
    return 0;
}

// The value at u of the density of the terms of a light profile (f, see
// LightProfileArgs), of its pieces, if any, or of its function
template<typename T> constexpr T
gmodel_profile_term(T u, const LightProfileArgs<T>& a)
{
    return a.npieces ? gmodel_profile_pieces_density(u, a)
                     : gmodel_profile_function(u, a.ntable > 0, a);
}

// The radius m where the density of a light profile of one term ends: that
// of its last piece, the scale of a term that ends, or that of the last
// point of its table
template<typename T> constexpr T
gmodel_profile_end(const LightProfileArgs<T>& a)
{
    const T scale = a.terms[1];
    if (a.npieces)
        return scale * a.pieces[6 * (a.npieces - 1) + 1];
    if (a.edge)
        return scale;
    return scale * std::exp(
            a.table_range[0] + (a.ntable - 1) * a.table_range[1]);
}

// The density of a light profile at the radius R = sqrt(R2) in the plane
// of its component and the height z above it: each term up to m = rmax /
// max(reach, q), the largest body of its shape in the sphere of radius
// rmax, whose plane reaches from the centre to reach times its radius
template<typename T> constexpr T
gmodel_profile_density(T R2, T z, T reach, const LightProfileArgs<T>& a)
{
    T density = 0;
    for (int k = 0; k < a.nterms; ++k)
    {
        const T* term = a.terms + 3 * k;
        const T q = term[2];
        const T m = std::sqrt(R2 + z * z / (q * q));
        if (m > a.rmax / std::max(reach, q))
            continue;
        density += term[0] * gmodel_profile_term(m / term[1], a);
    }
    return density;
}

// The surface density of the projection of a light profile on the sky, of
// the terms of that (each a f(m / s), m^2 = x^2 + y^2 / q^2), at the point
// x along its major axis and y along its minor axis, without a table
// (unless projected_table; or S of its pieces) and to any radius
template<typename T> constexpr T
gmodel_profile_surface_density(T x, T y, const LightProfileArgs<T>& a)
{
    T density = 0;
    for (int k = 0; k < a.nterms; ++k)
    {
        const T* term = a.terms + 3 * k;
        const T m = std::sqrt(x * x + y * y / (term[2] * term[2]));
        if (a.npieces)
            density += term[0] * gmodel_profile_pieces_surface_density(
                    m / term[1], a);
        else
            density += term[0] * gmodel_profile_function(
                    m / term[1], a.projected_table, a);
    }
    return density;
}

} // namespace gbkfit
