#pragma once

// The height traits: a density over the height

#include <algorithm>
#include <cassert>
#include <cmath>

#include "core/compiler.hpp"
#include "core/math/distributions.hpp"
#include "core/math/truncated.hpp"
#include "core/random.hpp"
#include "core/traits/nodes.hpp"
#include "core/traits/uids.hpp"

namespace gbkfit {

// The density height traits: a vertical profile of the density around the
// midplane (which vertical distortion traits displace), a pdf (it
// integrates to 1), at the height z above the midplane. The density lies
// within zmax (consts[0]) of the midplane: the profile is truncated to the
// heights [-zmax, zmax], and renormalised there, so that each column keeps
// its density (see _trunc_1d_pdf).
template<auto FunTrunc, typename T> constexpr void
rh_trait_pdf_1p(
        T& out,
        int rnidx, const T* rnodes, T r, T z,
        const T* consts, const T* params)
{
    T zmax = consts[0];
    bool use_rnodes = consts[1];
    T p1 = use_rnodes
            ? nodewise(r, rnidx, rnodes, params, 0, 1)
            : params[0];
    out = FunTrunc(z, 0, p1, -zmax, zmax);
}

template<auto FunTrunc, typename T> constexpr void
rh_trait_pdf_2p(
        T& out,
        int rnidx, const T* rnodes, int nrnodes, T r, T z,
        const T* consts, const T* params)
{
    T zmax = consts[0];
    bool use_rnodes = consts[1];
    T p1 = use_rnodes
            ? nodewise(r, rnidx, rnodes, params, 0, 1)
            : params[0];
    T p2 = use_rnodes
            ? nodewise(r, rnidx, rnodes, params, nrnodes, 1)
            : params[1];
    out = FunTrunc(z, 0, p1, p2, -zmax, zmax);
}

// A density height trait (see rh_trait_pdf_1p) over the heights
// [z - w, z + w]: the mean of its truncated profile there, and the offset
// of the centroid of its light there from z, from its pdf, its TAIL beyond
// a height and the antiderivative MOMENT of its first moment (see
// _trunc_1d_window)
template<auto PDF, auto TAIL, auto MOMENT, typename T> constexpr void
rh_trait_window_1p(
        Window1d<T>& out,
        int rnidx, const T* rnodes, T r, T z, T w,
        const T* consts, const T* params)
{
    T zmax = consts[0];
    bool use_rnodes = consts[1];
    T p1 = use_rnodes
            ? nodewise(r, rnidx, rnodes, params, 0, 1)
            : params[0];
    out = _trunc_1d_window<PDF, TAIL, MOMENT>(-zmax, zmax, z, w, T(0), p1);
}

template<auto PDF, auto TAIL, auto MOMENT, typename T> constexpr void
rh_trait_window_2p(
        Window1d<T>& out,
        int rnidx, const T* rnodes, int nrnodes, T r, T z, T w,
        const T* consts, const T* params)
{
    T zmax = consts[0];
    bool use_rnodes = consts[1];
    T p1 = use_rnodes
            ? nodewise(r, rnidx, rnodes, params, 0, 1)
            : params[0];
    T p2 = use_rnodes
            ? nodewise(r, rnidx, rnodes, params, nrnodes, 1)
            : params[1];
    out = _trunc_1d_window<PDF, TAIL, MOMENT>(
            -zmax, zmax, z, w, T(0), p1, p2);
}

// A random height above the midplane of the density height traits (see
// rh_trait_pdf_1p): of the truncated profile, NaN if it is none
template<auto FunTrunc, typename T> constexpr void
rh_trait_rnd_1p(
        T& out, RNG<T>& rng,
        int rnidx, const T* rnodes, int nrnodes, T r,
        const T* consts, const T* params)
{
    T zmax = consts[0];
    bool use_rnodes = consts[1];
    T p1 = use_rnodes
            ? nodewise(r, rnidx, rnodes, params, 0, 1)
            : params[0];
    out = FunTrunc(rng, 0, p1, -zmax, zmax);
}

template<auto FunTrunc, typename T> constexpr void
rh_trait_rnd_2p(
        T& out, RNG<T>& rng,
        int rnidx, const T* rnodes, int nrnodes, T r,
        const T* consts, const T* params)
{
    T zmax = consts[0];
    bool use_rnodes = consts[1];
    T p1 = use_rnodes
            ? nodewise(r, rnidx, rnodes, params, 0, 1)
            : params[0];
    T p2 = use_rnodes
            ? nodewise(r, rnidx, rnodes, params, nrnodes, 1)
            : params[1];
    out = FunTrunc(rng, 0, p1, p2, -zmax, zmax);
}

template<typename T> constexpr void
rh_trait_uniform_pdf(
        T& out,
        int rnidx, const T* rnodes, T r, T z,
        const T* consts, const T* params)
{
    rh_trait_pdf_1p<uniform_wm_1d_pdf_trunc<T>>(
            out, rnidx, rnodes, r, z, consts, params);
}

template<typename T> constexpr void
rh_trait_uniform_rnd(
        T& out, RNG<T>& rng,
        int rnidx, const T* rnodes, int nrnodes, T r,
        const T* consts, const T* params)
{
    rh_trait_rnd_1p<uniform_wm_1d_rnd_trunc<T>>(
            out, rng, rnidx, rnodes, nrnodes, r, consts, params);
}

template<typename T> constexpr void
rh_trait_exponential_pdf(
        T& out,
        int rnidx, const T* rnodes, T r, T z,
        const T* consts, const T* params)
{
    rh_trait_pdf_1p<exponential_1d_pdf_trunc<T>>(
            out, rnidx, rnodes, r, z, consts, params);
}

template<typename T> constexpr void
rh_trait_exponential_rnd(
        T& out, RNG<T>& rng,
        int rnidx, const T* rnodes, int nrnodes, T r,
        const T* consts, const T* params)
{
    rh_trait_rnd_1p<exponential_1d_rnd_trunc<T>>(
            out, rng, rnidx, rnodes, nrnodes, r, consts, params);
}

template<typename T> constexpr void
rh_trait_gauss_pdf(
        T& out,
        int rnidx, const T* rnodes, T r, T z,
        const T* consts, const T* params)
{
    rh_trait_pdf_1p<gauss_1d_pdf_trunc<T>>(
            out, rnidx, rnodes, r, z, consts, params);
}

template<typename T> constexpr void
rh_trait_gauss_rnd(
        T& out, RNG<T>& rng,
        int rnidx, const T* rnodes, int nrnodes, T r,
        const T* consts, const T* params)
{
    rh_trait_rnd_1p<gauss_1d_rnd_trunc<T>>(
            out, rng, rnidx, rnodes, nrnodes, r, consts, params);
}

template<typename T> constexpr void
rh_trait_ggauss_pdf(
        T& out,
        int rnidx, const T* rnodes, int nrnodes, T r, T z,
        const T* consts, const T* params)
{
    rh_trait_pdf_2p<ggauss_1d_pdf_trunc<T>>(
            out, rnidx, rnodes, nrnodes, r, z, consts, params);
}

template<typename T> constexpr void
rh_trait_ggauss_rnd(
        T& out, RNG<T>& rng,
        int rnidx, const T* rnodes, int nrnodes, T r,
        const T* consts, const T* params)
{
    rh_trait_rnd_2p<ggauss_1d_rnd_trunc<T>>(
            out, rng, rnidx, rnodes, nrnodes, r, consts, params);
}

template<typename T> constexpr void
rh_trait_lorentz_pdf(
        T& out,
        int rnidx, const T* rnodes, T r, T z,
        const T* consts, const T* params)
{
    rh_trait_pdf_1p<lorentz_1d_pdf_trunc<T>>(
            out, rnidx, rnodes, r, z, consts, params);
}

template<typename T> constexpr void
rh_trait_lorentz_rnd(
        T& out, RNG<T>& rng,
        int rnidx, const T* rnodes, int nrnodes, T r,
        const T* consts, const T* params)
{
    rh_trait_rnd_1p<lorentz_1d_rnd_trunc<T>>(
            out, rng, rnidx, rnodes, nrnodes, r, consts, params);
}

template<typename T> constexpr void
rh_trait_moffat_pdf(
        T& out,
        int rnidx, const T* rnodes, int nrnodes, T r, T z,
        const T* consts, const T* params)
{
    rh_trait_pdf_2p<moffat_1d_pdf_trunc<T>>(
            out, rnidx, rnodes, nrnodes, r, z, consts, params);
}

template<typename T> constexpr void
rh_trait_moffat_rnd(
        T& out, RNG<T>& rng,
        int rnidx, const T* rnodes, int nrnodes, T r,
        const T* consts, const T* params)
{
    rh_trait_rnd_2p<moffat_1d_rnd_trunc<T>>(
            out, rng, rnidx, rnodes, nrnodes, r, consts, params);
}

template<typename T> constexpr void
rh_trait_sech2_pdf(
        T& out,
        int rnidx, const T* rnodes, T r, T z,
        const T* consts, const T* params)
{
    rh_trait_pdf_1p<sech2_1d_pdf_trunc<T>>(
            out, rnidx, rnodes, r, z, consts, params);
}

template<typename T> constexpr void
rh_trait_sech2_rnd(
        T& out, RNG<T>& rng,
        int rnidx, const T* rnodes, int nrnodes, T r,
        const T* consts, const T* params)
{
    rh_trait_rnd_1p<sech2_1d_rnd_trunc<T>>(
            out, rng, rnidx, rnodes, nrnodes, r, consts, params);
}

// A tabulated density height trait (the vertical equilibrium in the
// gravity of the galaxy, see traits.RHTraitEquilibrium): its pdf at the
// n = consts[1] heights z_k = k zmax / (n - 1) from 0 to zmax = consts[0],
// linear between them, even in z and 0 beyond zmax, its tail beyond each,
// Q_k = int_z_k^zmax pdf (Q_0 = 1/2), and the first moment of that,
// L_k = int_z_k^zmax z pdf: 3 n node-wise parameters, the pdf at each
// height, then Q, then L, one after the other, linear between the nodes
// (its galaxy normalises them over [-zmax, zmax]).

// The interval k and the fraction t in it of the height a (0 <= a <=
// zmax) on the heights of a table of n of them from 0 to zmax
template<typename T> constexpr void
rh_table_interval(int& k, T& t, T a, T zmax, int n)
{
    const T u = std::min(a / zmax, T{1}) * (n - 1);
    k = std::min(static_cast<int>(u), n - 2);
    t = u - k;
}

template<typename T> GBKFIT_NOINLINE constexpr void
rh_trait_table_pdf(
        T& out,
        int rnidx, const T* rnodes, int nrnodes, T r, T z,
        const T* consts, const T* params)
{
    const T zmax = consts[0];
    const int n = static_cast<int>(consts[1]);
    // (a height that is not a number gives NaN, so that it is seen: its
    // conversion to int would be undefined)
    if (std::isnan(z) || std::abs(z) > zmax) {
        out = std::isnan(z) ? z : T{0};
        return;
    }
    int k = 0;
    T t = 0;
    rh_table_interval(k, t, std::abs(z), zmax, n);
    const T lo = nodewise(r, rnidx, rnodes, params, k * nrnodes, 1);
    const T hi = nodewise(r, rnidx, rnodes, params, (k + 1) * nrnodes, 1);
    out = lo + t * (hi - lo);
}

// The tail of a tabulated height trait beyond the height a >= 0, and the
// first moment of that: of Q and L at the height of its table above a,
// and of its pdf, linear, between there and a (terms of one sign, so
// precise where they are small); none beyond zmax
template<typename T> constexpr void
rh_trait_table_tail(
        T& tail, T& moment,
        int rnidx, const T* rnodes, int nrnodes, T r, T a,
        const T* consts, const T* params)
{
    const T zmax = consts[0];
    const int n = static_cast<int>(consts[1]);
    tail = moment = 0;
    if (!(a < zmax))
        return;
    int k = 0;
    T t = 0;
    rh_table_interval(k, t, a, zmax, n);
    const T dz = zmax / (n - 1);
    const T z1 = (k + 1) * dz;
    const T lo = nodewise(r, rnidx, rnodes, params, k * nrnodes, 1);
    const T hi = nodewise(r, rnidx, rnodes, params, (k + 1) * nrnodes, 1);
    const T p = lo + t * (hi - lo);
    const T span = z1 - a;
    tail = nodewise(r, rnidx, rnodes, params, (n + k + 1) * nrnodes, 1)
            + span * (p + hi) / 2;
    moment = nodewise(r, rnidx, rnodes, params, (2 * n + k + 1) * nrnodes, 1)
            + span / 6 * (p * (2 * a + z1) + hi * (a + 2 * z1));
}

// A tabulated height trait over the heights [z - w, z + w]: the mean of
// its profile there, and the offset of the centroid of its light there
// from z (see _window_1d). Of a stretch over which its pdf changes little,
// of its pdf, linear between its heights, exactly (a stretch below the
// midplane as its mirror above it: of the heights -h, and the moment about
// -z, the negative of that about z); of another, from its tails (see
// rh_trait_table_tail; minus L(|h|) is an antiderivative of h times its
// pdf). Its pdf at z and no offset for w = 0.
template<typename T> GBKFIT_NOINLINE constexpr void
rh_trait_table_window(
        Window1d<T>& out,
        int rnidx, const T* rnodes, int nrnodes, T r, T z, T w,
        const T* consts, const T* params)
{
    out = Window1d<T>{};
    if (!(w > 0)) {
        rh_trait_table_pdf(
                out.mean, rnidx, rnodes, nrnodes, r, z, consts, params);
        return;
    }
    const T zmax = consts[0];
    const int n = static_cast<int>(consts[1]);
    const T dz = zmax / (n - 1);
    const auto node = [&](int k) {
        return nodewise(r, rnidx, rnodes, params, k * nrnodes, 1);
    };
    const auto pdf = [&](T u) {
        T value = 0;
        rh_trait_table_pdf(
                value, rnidx, rnodes, nrnodes, r, z + u, consts, params);
        return value;
    };
    const auto flat = [&](T u0, T u1, T& share, T& moment) {
        const bool below = 2 * z + u0 + u1 < 0;
        const T x = below ? -z : z;
        const T v0 = below ? -u1 : u0;
        const T v1 = below ? -u0 : u1;
        int k0 = 0, k1 = 0;
        T t = 0;
        rh_table_interval(k0, t, std::max(x + v0, T{0}), zmax, n);
        rh_table_interval(k1, t, std::max(x + v1, T{0}), zmax, n);
        T sum = 0, sum_u = 0;
        for (int k = k0; k <= k1; ++k)
        {
            // (its part in the interval k, from x + a to x + b)
            const T a = std::max(v0, k * dz - x);
            const T b = std::min(v1, (k + 1) * dz - x);
            if (!(b > a))
                continue;
            const T lo = node(k);
            const T slope = (node(k + 1) - lo) / dz;
            const T pa = lo + slope * (x + a - k * dz);
            const T pb = lo + slope * (x + b - k * dz);
            sum += (b - a) * (pa + pb) / 2;
            sum_u += (b - a) / 6 * (pa * (2 * a + b) + pb * (a + 2 * b));
        }
        share += sum;
        moment += below ? -sum_u : sum_u;
    };
    const auto steep = [&](T u0, T u1, T& share, T& moment) {
        T tail0 = 0, tail1 = 0, moment0 = 0, moment1 = 0;
        rh_trait_table_tail(
                tail0, moment0, rnidx, rnodes, nrnodes, r, std::abs(z + u0),
                consts, params);
        rh_trait_table_tail(
                tail1, moment1, rnidx, rnodes, nrnodes, r, std::abs(z + u1),
                consts, params);
        const T p = std::abs(tail0 - tail1);
        share += p;
        moment += moment0 - moment1 - z * p;
    };
    out = _window_1d(-zmax, zmax, z, w, T{0}, T{1}, pdf, flat, steep);
}

// A random height of a tabulated height trait: the side of the midplane,
// then the height a of the tail Q(a) = min(u, 1 - u) of a uniform draw u:
// its interval (by bisection on Q), and its fraction t there, of the
// quadratic Q_k - dz t (p_k + t (p_(k+1) - p_k) / 2)
template<typename T> GBKFIT_NOINLINE constexpr void
rh_trait_table_rnd(
        T& out, RNG<T>& rng,
        int rnidx, const T* rnodes, int nrnodes, T r,
        const T* consts, const T* params)
{
    const T zmax = consts[0];
    const int n = static_cast<int>(consts[1]);
    const T u = rng();
    const T q = std::min(u, 1 - u);
    auto tail = [&](int k) {
        return nodewise(r, rnidx, rnodes, params, (n + k) * nrnodes, 1);
    };
    int lo = 0, hi = n - 1;
    while (hi - lo > 1) {
        const int mid = (lo + hi) / 2;
        (tail(mid) >= q ? lo : hi) = mid;
    }
    const T dz = zmax / (n - 1);
    const T p0 = nodewise(r, rnidx, rnodes, params, lo * nrnodes, 1);
    const T p1 = nodewise(r, rnidx, rnodes, params, (lo + 1) * nrnodes, 1);
    // (dz (p0 t + (p1 - p0) t^2 / 2) = Q_lo - q, for t in [0, 1]: the
    // root of a t^2 + b t = c, a = (p1 - p0) / 2, b = p0, c = (Q_lo - q)
    // / dz, stable where a is 0)
    const T c = (tail(lo) - q) / dz;
    const T a = (p1 - p0) / 2;
    const T disc = std::sqrt(std::max(p0 * p0 + 4 * a * c, T{0}));
    const T denom = p0 + disc;
    const T t = denom > 0 ? std::min(std::max(2 * c / denom, T{0}), T{1})
                          : T{0};
    const T a_height = (lo + t) * dz;
    out = u < T{0.5} ? -a_height : a_height;
}

template<typename T> constexpr void
rh_trait(
        T& out,
        int uid, const T* consts, const T* params,
        int rnidx, const T* rnodes, int nrnodes,
        T r, T z)
{
    switch (uid)
    {
    // The vertical distribution of the density (light or absorbers):
    // probability density functions that integrate to 1.
    case RHT_UID_UNIFORM:
        rh_trait_uniform_pdf(
                out, rnidx, rnodes, r, z, consts, params);
        break;
    case RHT_UID_EXP:
        rh_trait_exponential_pdf(
                out, rnidx, rnodes, r, z, consts, params);
        break;
    case RHT_UID_GAUSS:
        rh_trait_gauss_pdf(
                out, rnidx, rnodes, r, z, consts, params);
        break;
    case RHT_UID_GGAUSS:
        rh_trait_ggauss_pdf(
                out, rnidx, rnodes, nrnodes, r, z, consts, params);
        break;
    case RHT_UID_LORENTZ:
        rh_trait_lorentz_pdf(
                out, rnidx, rnodes, r, z, consts, params);
        break;
    case RHT_UID_MOFFAT:
        rh_trait_moffat_pdf(
                out, rnidx, rnodes, nrnodes, r, z, consts, params);
        break;
    case RHT_UID_SECH2:
        rh_trait_sech2_pdf(
                out, rnidx, rnodes, r, z, consts, params);
        break;
    case RHT_UID_TABLE:
        rh_trait_table_pdf(
                out, rnidx, rnodes, nrnodes, r, z, consts, params);
        break;
    default:
        out = NAN;
        assert(false);
        break;
    }
}

// A density height trait (see rh_trait) over the heights [z - w, z + w]:
// what a voxel that spans them takes of a profile, its mean there, and
// where in the voxel, the offset of the centroid of its light there from
// z (see rh_trait_window_1p); exact for a profile thinner than the voxel.
// Its pdf at z and no offset for w = 0.
template<typename T> constexpr void
rh_trait_window(
        Window1d<T>& out,
        int uid, const T* consts, const T* params,
        int rnidx, const T* rnodes, int nrnodes,
        T r, T z, T w)
{
    switch (uid)
    {
    case RHT_UID_UNIFORM:
        rh_trait_window_1p<
                uniform_wm_1d_pdf<T>, uniform_wm_1d_tail<T>,
                uniform_wm_1d_moment<T>>(
                out, rnidx, rnodes, r, z, w, consts, params);
        break;
    case RHT_UID_EXP:
        rh_trait_window_1p<
                exponential_1d_pdf<T>, exponential_1d_tail<T>,
                exponential_1d_moment<T>>(
                out, rnidx, rnodes, r, z, w, consts, params);
        break;
    case RHT_UID_GAUSS:
        rh_trait_window_1p<
                gauss_1d_pdf<T>, gauss_1d_tail<T>, gauss_1d_moment<T>>(
                out, rnidx, rnodes, r, z, w, consts, params);
        break;
    case RHT_UID_GGAUSS:
        rh_trait_window_2p<
                ggauss_1d_pdf<T>, ggauss_1d_tail<T>, ggauss_1d_moment<T>>(
                out, rnidx, rnodes, nrnodes, r, z, w, consts, params);
        break;
    case RHT_UID_LORENTZ:
        rh_trait_window_1p<
                lorentz_1d_pdf<T>, lorentz_1d_tail<T>, lorentz_1d_moment<T>>(
                out, rnidx, rnodes, r, z, w, consts, params);
        break;
    case RHT_UID_MOFFAT:
        rh_trait_window_2p<
                moffat_1d_pdf<T>, moffat_1d_tail<T>, moffat_1d_moment<T>>(
                out, rnidx, rnodes, nrnodes, r, z, w, consts, params);
        break;
    case RHT_UID_SECH2:
        rh_trait_window_1p<
                sech2_1d_pdf<T>, sech2_1d_tail<T>, sech2_1d_moment<T>>(
                out, rnidx, rnodes, r, z, w, consts, params);
        break;
    case RHT_UID_TABLE:
        rh_trait_table_window(
                out, rnidx, rnodes, nrnodes, r, z, w, consts, params);
        break;
    default:
        out.mean = out.offset = NAN;
        assert(false);
        break;
    }
}

template<typename T> constexpr void
rh_trait_rnd(
        T& out, RNG<T>& rng,
        int uid, const T* consts, const T* params,
        int rnidx, const T* rnodes, int nrnodes,
        T r)
{
    switch (uid)
    {
    case RHT_UID_UNIFORM:
        rh_trait_uniform_rnd(
                out, rng, rnidx, rnodes, nrnodes, r, consts, params);
        break;
    case RHT_UID_EXP:
        rh_trait_exponential_rnd(
                out, rng, rnidx, rnodes, nrnodes, r, consts, params);
        break;
    case RHT_UID_GAUSS:
        rh_trait_gauss_rnd(
                out, rng, rnidx, rnodes, nrnodes, r, consts, params);
        break;
    case RHT_UID_GGAUSS:
        rh_trait_ggauss_rnd(
                out, rng, rnidx, rnodes, nrnodes, r, consts, params);
        break;
    case RHT_UID_LORENTZ:
        rh_trait_lorentz_rnd(
                out, rng, rnidx, rnodes, nrnodes, r, consts, params);
        break;
    case RHT_UID_MOFFAT:
        rh_trait_moffat_rnd(
                out, rng, rnidx, rnodes, nrnodes, r, consts, params);
        break;
    case RHT_UID_SECH2:
        rh_trait_sech2_rnd(
                out, rng, rnidx, rnodes, nrnodes, r, consts, params);
        break;
    case RHT_UID_TABLE:
        rh_trait_table_rnd(
                out, rng, rnidx, rnodes, nrnodes, r, consts, params);
        break;
    default:
        out = NAN;
        assert(false);
        break;
    }
}

} // namespace gbkfit
