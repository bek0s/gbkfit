#pragma once

// Random points of the polar traits

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>

#include "core/constants.hpp"
#include "core/math/basics.hpp"
#include "core/math/distributions.hpp"
#include "core/math/quadrature.hpp"
#include "core/random.hpp"
#include "core/traits/nodes.hpp"
#include "core/traits/polar.hpp"
#include "core/traits/uids.hpp"

namespace gbkfit {

template<typename T> constexpr void
rp_trait_sample_polar_coords(
        T& out_r, T& out_t, RNG<T>& rng, T rmin, T rmax)
{
    out_r = std::sqrt(rmax * rmax + (rmin * rmin - rmax * rmax) * rng());
    out_t = 2 * PI<T> * rng();
}

// A point of the ring of the node rnidx (of the radii within
// rnodes[1] - rnodes[0] of it), at a uniform azimuth out_t, and of the
// radius out_r drawn from the density r w(r): w(r) >= 0 is the
// azimuthal mean of the trait at the radius, smooth on either side of
// the node (node-wise values have a kink there; |w| has one where they
// change sign, which the quadrature takes to about a percent), so that
// the clouds of a ring follow its trait across it. By inversion of its
// integral over the side of the node of the radius (see
// invert_integral), of one random number: the radius moves continuously
// with w, and so the clouds with the parameters of the model (by
// rejection, of a number of draws that w decides, they jumped).
template<typename T, typename Weight> constexpr void
rp_trait_sample_polar_coords_ring(
        T& out_r, T& out_t, RNG<T>& rng, int rnidx, const T* rnodes,
        const Weight& weight)
{
    const T half_ring_width = rnodes[1] - rnodes[0];
    const T rmin = rnodes[rnidx] - half_ring_width;
    const T rmid = rnodes[rnidx];
    const T rmax = rnodes[rnidx] + half_ring_width;
    auto density = [&](T r) { return r * weight(r); };
    const T inner = gauss_legendre_8(rmin, rmid, density);
    const T outer = gauss_legendre_8(rmid, rmax, density);
    // (in this order on every driver)
    const T target = rng() * (inner + outer);
    out_t = 2 * PI<T> * rng();
    out_r = target < inner
            ? invert_integral(rmin, rmid, inner, target, density)
            : invert_integral(rmid, rmax, outer, target - inner, density);
}

// A point of the ring of the node rnidx of a radial profile (|profile(r)|)
template<typename T, typename Profile> constexpr void
rp_trait_profile_rnd(
        T& out_r, T& out_t, RNG<T>& rng, int rnidx, const T* rnodes,
        const Profile& profile)
{
    rp_trait_sample_polar_coords_ring(
            out_r, out_t, rng, rnidx, rnodes,
            [&](T r) { return std::abs(profile(r)); });
}

template<typename T> constexpr void
rp_trait_uniform_rnd(
        T& out_r, T& out_t, RNG<T>& rng, const T* rnodes, int nrnodes)
{
    T rmin = rnodes[0];
    T rmax = rnodes[nrnodes - 1];
    rp_trait_sample_polar_coords(out_r, out_t, rng, rmin, rmax);
}

template<typename T> constexpr void
rp_trait_exponential_rnd(
        T& out_r, T& out_t, RNG<T>& rng, int rnidx, const T* rnodes,
        const T* params)
{
    rp_trait_profile_rnd(out_r, out_t, rng, rnidx, rnodes, [&](T r) {
        T out = 0;
        p_trait_exponential(out, r, params);
        return out;
    });
}

template<typename T> constexpr void
rp_trait_gauss_rnd(
        T& out_r, T& out_t, RNG<T>& rng, int rnidx, const T* rnodes,
        const T* params)
{
    rp_trait_profile_rnd(out_r, out_t, rng, rnidx, rnodes, [&](T r) {
        T out = 0;
        p_trait_gauss(out, r, params);
        return out;
    });
}

template<typename T> constexpr void
rp_trait_ggauss_rnd(
        T& out_r, T& out_t, RNG<T>& rng, int rnidx, const T* rnodes,
        const T* params)
{
    rp_trait_profile_rnd(out_r, out_t, rng, rnidx, rnodes, [&](T r) {
        T out = 0;
        p_trait_ggauss(out, r, params);
        return out;
    });
}

template<typename T> constexpr void
rp_trait_lorentz_rnd(
        T& out_r, T& out_t, RNG<T>& rng, int rnidx, const T* rnodes,
        const T* params)
{
    rp_trait_profile_rnd(out_r, out_t, rng, rnidx, rnodes, [&](T r) {
        T out = 0;
        p_trait_lorentz(out, r, params);
        return out;
    });
}

template<typename T> constexpr void
rp_trait_moffat_rnd(
        T& out_r, T& out_t, RNG<T>& rng, int rnidx, const T* rnodes,
        const T* params)
{
    rp_trait_profile_rnd(out_r, out_t, rng, rnidx, rnodes, [&](T r) {
        T out = 0;
        p_trait_moffat(out, r, params);
        return out;
    });
}

template<typename T> constexpr void
rp_trait_sech2_rnd(
        T& out_r, T& out_t, RNG<T>& rng, int rnidx, const T* rnodes,
        const T* params)
{
    rp_trait_profile_rnd(out_r, out_t, rng, rnidx, rnodes, [&](T r) {
        T out = 0;
        p_trait_sech2(out, r, params);
        return out;
    });
}

// The integral over the plane of the radial profile f of a round blob of
// amplitude 1, size s and shape b, and a random radius of a point of the
// blob (of density f(rho) rho): exponential exp(-rho / s), Gaussian
// exp(-rho^2 / (2 s^2)), generalised Gaussian exp(-(rho / s)^b) and Moffat
// (1 + (rho / s)^2)^(-b) (for b > 1)
template<typename T> constexpr T
mixture_blob_norm_exponential(T s, T b)
{
    (void)b;
    return 2 * PI<T> * s * s;
}

template<typename T> constexpr T
mixture_blob_radius_exponential(RNG<T>& rng, T s, T b)
{
    (void)b;
    return -s * std::log(rng() * rng());
}

template<typename T> constexpr T
mixture_blob_norm_gauss(T s, T b)
{
    (void)b;
    return 2 * PI<T> * s * s;
}

template<typename T> constexpr T
mixture_blob_radius_gauss(RNG<T>& rng, T s, T b)
{
    (void)b;
    return s * std::sqrt(-2 * std::log(rng()));
}

template<typename T> constexpr T
mixture_blob_norm_ggauss(T s, T b)
{
    return 2 * PI<T> * s * s * std::tgamma(2 / b) / b;
}

template<typename T> constexpr T
mixture_blob_radius_ggauss(RNG<T>& rng, T s, T b)
{
    return s * std::pow(gamma_rnd(rng, 2 / b), 1 / b);
}

template<typename T> constexpr T
mixture_blob_norm_moffat(T s, T b)
{
    return PI<T> * s * s / (b - 1);
}

template<typename T> constexpr T
mixture_blob_radius_moffat(RNG<T>& rng, T s, T b)
{
    return s * std::sqrt(std::pow(rng(), 1 / (1 - b)) - 1);
}

// A random point of a mixture of nblobs blobs (see p_trait_mixture_1p and
// p_trait_mixture_2p, of NP parameters each): a blob, drawn by its flux
// (|amplitude| times its integral times its axis ratio), a point of it,
// and the sign of its amplitude
template<auto Norm, auto Radius, int NP, typename T> constexpr void
rp_trait_mixture_rnd(
        T& out_s, T& out_r, T& out_t, RNG<T>& rng,
        const T* consts, const T* params)
{
    const int nblobs = std::rint(consts[0]);
    // The parameters of the blobs: r, t, a, s, (b,) q, p
    const T* blob_r = params;
    const T* blob_t = params + nblobs;
    const T* blob_a = params + 2 * nblobs;
    const T* blob_s = params + 3 * nblobs;
    const T* blob_b = NP == 7 ? params + 4 * nblobs : nullptr;
    const T* blob_q = params + (NP - 2) * nblobs;
    const T* blob_p = params + (NP - 1) * nblobs;
    T total = 0;
    for (int i = 0; i < nblobs; ++i)
        total += std::abs(blob_a[i] * blob_q[i])
                * Norm(blob_s[i], blob_b ? blob_b[i] : T{0});
    // Draw a blob by its flux
    const T u = rng() * total;
    int i = 0;
    T sum = 0;
    for (; i < nblobs - 1; ++i)
    {
        sum += std::abs(blob_a[i] * blob_q[i])
                * Norm(blob_s[i], blob_b ? blob_b[i] : T{0});
        if (u < sum)
            break;
    }
    // A point of the blob, in its frame (elongated along its x axis)
    const T rho = Radius(rng, blob_s[i], blob_b ? blob_b[i] : T{0});
    const T psi = 2 * PI<T> * rng();
    const T xb = rho * std::cos(psi);
    const T yb = blob_q[i] * rho * std::sin(psi);
    // Back to the disk plane: the inverse of transform_lh_rotate_z by the
    // angle of the blob, from its centre
    const T t = blob_t[i] * DEG_TO_RAD<T>;
    const T phi = t + blob_p[i] * DEG_TO_RAD<T>;
    const T x = blob_r[i] * std::cos(t)
            - std::sin(phi) * xb - std::cos(phi) * yb;
    const T y = blob_r[i] * std::sin(t)
            + std::cos(phi) * xb - std::sin(phi) * yb;
    out_r = std::sqrt(x * x + y * y);
    out_t = std::atan2(y, x);
    out_s = blob_a[i] < 0 ? -1 : 1;
}

template<typename T> constexpr void
rp_trait_mixture_exponential_rnd(
        T& out_s, T& out_r, T& out_t, RNG<T>& rng,
        const T* consts, const T* params)
{
    rp_trait_mixture_rnd<
            mixture_blob_norm_exponential<T>, mixture_blob_radius_exponential<T>,
            6>(out_s, out_r, out_t, rng, consts, params);
}

template<typename T> constexpr void
rp_trait_mixture_gauss_rnd(
        T& out_s, T& out_r, T& out_t, RNG<T>& rng,
        const T* consts, const T* params)
{
    rp_trait_mixture_rnd<
            mixture_blob_norm_gauss<T>, mixture_blob_radius_gauss<T>,
            6>(out_s, out_r, out_t, rng, consts, params);
}

template<typename T> constexpr void
rp_trait_mixture_ggauss_rnd(
        T& out_s, T& out_r, T& out_t, RNG<T>& rng,
        const T* consts, const T* params)
{
    rp_trait_mixture_rnd<
            mixture_blob_norm_ggauss<T>, mixture_blob_radius_ggauss<T>,
            7>(out_s, out_r, out_t, rng, consts, params);
}

template<typename T> constexpr void
rp_trait_mixture_moffat_rnd(
        T& out_s, T& out_r, T& out_t, RNG<T>& rng,
        const T* consts, const T* params)
{
    rp_trait_mixture_rnd<
            mixture_blob_norm_moffat<T>, mixture_blob_radius_moffat<T>,
            7>(out_s, out_r, out_t, rng, consts, params);
}

// A point of the ring of the node rnidx of the node-wise amplitude a
// (params[i]): of the radius drawn from |a|, and out_s the sign of a there
template<typename T> constexpr void
rp_trait_nw_uniform_rnd(
        T& out_s, T& out_r, T& out_t, RNG<T>& rng, int rnidx,
        const T* rnodes, const T* params)
{
    rp_trait_sample_polar_coords_ring(
            out_r, out_t, rng, rnidx, rnodes,
            [&](T r) {
                return std::abs(ring_nodewise(r, rnidx, rnodes, params, 0));
            });
    out_s = ring_nodewise(out_r, rnidx, rnodes, params, 0) < 0 ? -1 : 1;
}

// Draw the azimuth out_t of a cloud from |cos(k (t - p))| (k > 0, p in
// radians): one of its 2k lobes, centred on p + j pi / k, then the offset d
// from the centre of the lobe, whose density cos(k d) on (-pi / 2k, pi /
// 2k) has the cdf (1 + sin(k d)) / 2; out_s is the sign of the cosine
// there, positive in the even lobes.
template<typename T> constexpr void
harmonic_azimuth_rnd(T& out_s, T& out_t, RNG<T>& rng, int k, T p)
{
    int j = std::min(int(rng() * 2 * k), 2 * k - 1);
    T d = std::asin(2 * rng() - 1) / k;
    out_t = wrap_angle(p + j * PI<T> / k + d);
    out_s = j % 2 ? -1 : 1;
}

// A point of the ring of the node rnidx of a harmonic a cos(k (t - p)), of
// the node-wise a and p (params): of the radius drawn from |a| (the
// azimuthal mean of the |harmonic| is |a| times a constant), and the
// azimuth from the |cosine| of the p there; out_s is the sign of the
// harmonic at the point.
template<typename T> constexpr void
rp_trait_nw_harmonic_rnd(
        T& out_s, T& out_r, T& out_t, RNG<T>& rng,
        int rnidx, const T* rnodes, int nrnodes,
        const T* consts, const T* params)
{
    rp_trait_sample_polar_coords_ring(
            out_r, out_t, rng, rnidx, rnodes,
            [&](T r) {
                return std::abs(ring_nodewise(r, rnidx, rnodes, params, 0));
            });
    out_s = ring_nodewise(out_r, rnidx, rnodes, params, 0) < 0 ? -1 : 1;
    // (a harmonic of order 0 is uniform, and has no phase parameter)
    int k = std::rint(consts[0]);
    if (k == 0)
        return;
    T p = ring_nodewise(out_r, rnidx, rnodes, params, nrnodes)
            * DEG_TO_RAD<T>;
    T lobe = 1;
    harmonic_azimuth_rnd(lobe, out_t, rng, k, p);
    out_s *= lobe;
}

// A cloud of a spiral density wave in the ring rnidx: of the radius drawn
// from |a| (see rp_trait_nw_harmonic_rnd), and the azimuth from the
// |harmonic| a cos(m (theta - p) - f) of the f there, whose maxima are at
// the azimuths p + f / m (see harmonic_azimuth_rnd); out_s is its sign
// at the point.
template<typename T> constexpr void
rp_trait_spiral_rnd(
        T& out_s, T& out_r, T& out_t, RNG<T>& rng,
        int rnidx, const T* rnodes, int nrnodes,
        const T* consts, const T* params)
{
    int m = std::rint(consts[0]);
    int offset = std::rint(consts[1]);
    rp_trait_sample_polar_coords_ring(
            out_r, out_t, rng, rnidx, rnodes,
            [&](T r) {
                return std::abs(
                        ring_nodewise(r, rnidx, rnodes, params, offset));
            });
    out_s = ring_nodewise(out_r, rnidx, rnodes, params, offset) < 0 ? -1 : 1;
    T f = ring_nodewise(out_r, rnidx, rnodes, params, offset + nrnodes);
    T p = params[0] * DEG_TO_RAD<T> + f / m;
    T lobe = 1;
    harmonic_azimuth_rnd(lobe, out_t, rng, m, p);
    out_s *= lobe;
}

// The azimuth out_t of a cloud of a distortion of the phase p (radians)
// and the width w (radians, the arc length s over the radius): p + d, d
// drawn from a Gaussian of the width truncated to a turn, by rejection, of
// Gaussian draws for narrow ones, and of uniform draws for wide ones (both
// accept most draws)
template<typename T> constexpr void
distortion_azimuth_rnd(T& out_t, RNG<T>& rng, T p, T w)
{
    T d = 0;
    if (w < PI<T>) {
        do {
            d = w * normal_rnd(rng);
        } while (std::abs(d) > PI<T>);
    } else {
        do {
            d = PI<T> * (2 * rng() - 1);
        } while (rng() > std::exp(-d * d / (2 * w * w)));
    }
    out_t = wrap_angle(p + d);
}

// A point of the ring of the node rnidx of a distortion a exp(-(t r)^2 / (2
// s^2)) (t, the azimuth from p, within half a turn), of the node-wise a, p
// and s (params): of the radius drawn from its azimuthal mean, |a| (|s| /
// r) erf(pi r / (sqrt(2) |s|)) (times 1 / sqrt(2 pi)); at the azimuth
// from p of the width s / r (see distortion_azimuth_rnd); out_s is the
// sign of a there.
template<typename T> constexpr void
rp_trait_nw_distortion_rnd(
        T& out_s, T& out_r, T& out_t, RNG<T>& rng,
        int rnidx, const T* rnodes, int nrnodes,
        const T* params)
{
    auto at = [&](T r, int k) {
        return ring_nodewise(r, rnidx, rnodes, params, k * nrnodes);
    };
    rp_trait_sample_polar_coords_ring(
            out_r, out_t, rng, rnidx, rnodes,
            [&](T r) {
                const T s = std::abs(at(r, 2));
                return s > 0 && r > 0
                        ? std::abs(at(r, 0)) * (s / r)
                          * std::erf(PI<T> * r / (std::sqrt(T(2)) * s))
                        : T(0);
            });
    out_s = at(out_r, 0) < 0 ? -1 : 1;
    distortion_azimuth_rnd(
            out_t, rng, at(out_r, 1) * DEG_TO_RAD<T>,
            std::abs(at(out_r, 2) / out_r));
}

// A point of a free map (see rp_trait_map): a cell drawn by its |density|,
// and the sign of its density; the point is uniform in the cell (nearest),
// or about its centre by the sum of two uniforms along each axis (linear:
// a pyramid of a half-width of one cell, whose sum over the cells, each
// times its density, is the bilinear density)
template<typename T> constexpr void
rp_trait_map_rnd(
        T& out_s, T& out_r, T& out_t, RNG<T>& rng,
        const T* consts, const T* params)
{
    const int nx = std::rint(consts[0]);
    const int ny = std::rint(consts[1]);
    const T step = consts[2];
    const bool linear = consts[3] != 0;
    const int ncells = nx * ny;
    T total = 0;
    for (int k = 0; k < ncells; ++k)
        total += std::abs(params[k]);
    const T u = rng() * total;
    int k = 0;
    T sum = 0;
    for (; k < ncells - 1; ++k)
    {
        sum += std::abs(params[k]);
        if (u < sum)
            break;
    }
    // The position in the cell from its corner (in this order on every
    // driver)
    T dx = rng();
    T dy = rng();
    if (linear)
    {
        dx += rng() - T(0.5);
        dy += rng() - T(0.5);
    }
    const T x = (k % nx + dx - T(nx) / 2) * step;
    const T y = (k / nx + dy - T(ny) / 2) * step;
    out_r = std::sqrt(x * x + y * y);
    out_t = std::atan2(y, x);
    out_s = params[k] < 0 ? -1 : 1;
}

// The offset x >= 0 beyond the last node rl of a cloud of a tail of the
// scale h, drawn from r exp(-x / h) (r = rl + x) by inversion of its
// cdf, 1 - exp(-x / h) (rl + h + x) / (rl + h), of one random number u:
// in y = x / h and a = rl / h + 1, the root of y - log(1 + y / a) =
// -log(1 - u), whose left side grows and is convex in y. By Newton's
// method from -log(1 - u) (the root for rl much larger than h, at or
// below the root): the steps fall quadratically, and one of sqrt(eps)
// of 1 + y leaves y at its rounding. The offset moves continuously with
// h (a mixture of an exponential and a gamma, chosen by u, jumped).
template<typename T> constexpr T
tail_offset_rnd(RNG<T>& rng, T rl, T h)
{
    const T a = rl / h + 1;
    // (1 - u is as uniform as u, which is never 0 or 1)
    const T target = -std::log(rng());
    const T tolerance = std::sqrt(std::numeric_limits<T>::epsilon());
    T y = target;
    for (int i = 0; i < 100; ++i) {
        const T step = (y - std::log1p(y / a) - target) / (1 - 1 / (a + y));
        y -= step;
        if (std::abs(step) <= tolerance * (1 + y))
            break;
    }
    return h * y;
}

// A cloud of the tail of a density polar trait (see rp_trait_tail): of
// the radius r = rl + x drawn from r exp(-x / h) (see tail_offset_rnd),
// at which it is drawn as in its rings (the azimuth and out_s, the sign
// of the trait there, for the node-wise traits); that of a distortion,
// whose azimuthal mean falls faster still, by rejection. Its constants
// start with the edge of its component.
template<typename T> constexpr void
rp_trait_tail_rnd(
        T& out_s, T& out_r, T& out_t, RNG<T>& rng,
        int uid, const T* consts, const T* params,
        const T* rnodes, int nrnodes)
{
    const T e = consts[0];
    consts += 1;
    const int n = nrnodes - 1;
    const T rl = rnodes[n];
    const T h = rp_trait_tail_scale(
            uid, rp_trait_log_slope(uid, consts, params, rnodes, nrnodes),
            rl, e);
    auto radius = [&]() { return rl + tail_offset_rnd(rng, rl, h); };
    out_r = radius();
    out_t = 2 * PI<T> * rng();
    switch (uid)
    {
    case PT_UID_NW_UNIFORM:
        out_s = params[n] < 0 ? -1 : 1;
        break;
    case PT_UID_NW_HARMONIC: {
        out_s = params[n] < 0 ? -1 : 1;
        const int k = std::rint(consts[0]);
        if (k == 0)
            break;
        T lobe = 1;
        harmonic_azimuth_rnd(
                lobe, out_t, rng, k, params[nrnodes + n] * DEG_TO_RAD<T>);
        out_s *= lobe;
        break;
    }
    case RPT_UID_SPIRAL: {
        const int m = std::rint(consts[0]);
        const int offset = std::rint(consts[1]);
        out_s = params[offset + n] < 0 ? -1 : 1;
        const T p = params[0] * DEG_TO_RAD<T>
                + params[offset + nrnodes + n] / m;
        T lobe = 1;
        harmonic_azimuth_rnd(lobe, out_t, rng, m, p);
        out_s *= lobe;
        break;
    }
    case PT_UID_NW_DISTORTION: {
        // (its azimuthal mean over that of its amplitude, (s / r) erf(pi
        // r / (sqrt(2) s)), falls with r)
        const T s = std::abs(params[2 * nrnodes + n]);
        auto mean = [&](T r) {
            return s * std::erf(PI<T> * r / (std::sqrt(T(2)) * s)) / r;
        };
        const T mean_max = s > 0 ? mean(rl) : T(0);
        while (rng() * mean_max > mean(out_r))
            out_r = radius();
        out_s = params[n] < 0 ? -1 : 1;
        distortion_azimuth_rnd(
                out_t, rng, params[nrnodes + n] * DEG_TO_RAD<T>,
                std::abs(s / out_r));
        break;
    }
    default:
        // (a radial profile: the sign is that of the flux of its pool)
        break;
    }
}

// A cloud of a density polar trait in the ring ridx (around the subnode
// ridx + 1), or within the last node, of a trait with an analytical
// integral. Its constants start with the edge of its component.
template<typename T> constexpr void
rp_trait_rnd(
        T& out_s, T& out_r, T& out_t, RNG<T>& rng,
        int uid, const T* consts, const T* params,
        int ridx, const T* rnodes, int nrnodes)
{
    consts += 1;
    // Convert ring index to rnode index
    auto rnidx = ridx + 1;

    switch (uid)
    {
    case PT_UID_UNIFORM:
        rp_trait_uniform_rnd(
                out_r, out_t,
                rng, rnodes, nrnodes);
        break;
    case PT_UID_EXP:
        rp_trait_exponential_rnd(
                out_r, out_t,
                rng, rnidx, rnodes, params);
        break;
    case PT_UID_GAUSS:
        rp_trait_gauss_rnd(
                out_r, out_t,
                rng, rnidx, rnodes, params);
        break;
    case PT_UID_GGAUSS:
        rp_trait_ggauss_rnd(
                out_r, out_t,
                rng, rnidx, rnodes, params);
        break;
    case PT_UID_LORENTZ:
        rp_trait_lorentz_rnd(
                out_r, out_t,
                rng, rnidx, rnodes, params);
        break;
    case PT_UID_MOFFAT:
        rp_trait_moffat_rnd(
                out_r, out_t,
                rng, rnidx, rnodes, params);
        break;
    case PT_UID_SECH2:
        rp_trait_sech2_rnd(
                out_r, out_t,
                rng, rnidx, rnodes, params);
        break;
    case PT_UID_MIXTURE_EXP:
        rp_trait_mixture_exponential_rnd(
                out_s, out_r, out_t,
                rng, consts, params);
        break;
    case PT_UID_MIXTURE_GAUSS:
        rp_trait_mixture_gauss_rnd(
                out_s, out_r, out_t,
                rng, consts, params);
        break;
    case PT_UID_MIXTURE_GGAUSS:
        rp_trait_mixture_ggauss_rnd(
                out_s, out_r, out_t,
                rng, consts, params);
        break;
    case PT_UID_MIXTURE_MOFFAT:
        rp_trait_mixture_moffat_rnd(
                out_s, out_r, out_t,
                rng, consts, params);
        break;
    case PT_UID_NW_UNIFORM:
        rp_trait_nw_uniform_rnd(
                out_s, out_r, out_t,
                rng, rnidx, rnodes, params);
        break;
    case PT_UID_NW_HARMONIC:
        rp_trait_nw_harmonic_rnd(
                out_s, out_r, out_t,
                rng, rnidx, rnodes, nrnodes, consts, params);
        break;
    case RPT_UID_SPIRAL:
        rp_trait_spiral_rnd(
                out_s, out_r, out_t,
                rng, rnidx, rnodes, nrnodes, consts, params);
        break;
    case PT_UID_NW_DISTORTION:
        rp_trait_nw_distortion_rnd(
                out_s, out_r, out_t,
                rng, rnidx, rnodes, nrnodes, params);
        break;
    case RPT_UID_MAP:
        rp_trait_map_rnd(
                out_s, out_r, out_t,
                rng, consts, params);
        break;
    default:
        out_s = NAN;
        out_r = NAN;
        out_t = NAN;
        assert(false);
        break;
    }
}

} // namespace gbkfit
