#pragma once

// The dispersion traits, and the factors of a velocity or a dispersion
// with the height

#include <algorithm>
#include <cassert>
#include <cmath>

#include "core/traits/nodes.hpp"
#include "core/traits/polar.hpp"
#include "core/traits/uids.hpp"

namespace gbkfit {

// The factors of the velocity and dispersion height traits at the height
// z, with the parameter p of the trait (node-wise if consts[0] is true):
// max(0, |z| - p), which grows linearly above the height p (e.g. a lag,
// with a polar trait of the lag per unit height), and exp(-|z| / p) and
// exp(-z^2 / (2 p^2)), which fall with the scale height p.
template<typename T> constexpr T
h_factor_param(int rnidx, const T* rnodes, T r, const T* consts,
               const T* params)
{
    const bool use_rnodes = consts[0];
    return use_rnodes ? nodewise(r, rnidx, rnodes, params, 0, 1) : params[0];
}

template<typename T> constexpr T
h_factor_linear(T z, T p)
{
    return std::max(T{0}, std::abs(z) - p);
}

template<typename T> constexpr T
h_factor_exponential(T z, T p)
{
    return std::exp(-std::abs(z) / p);
}

template<typename T> constexpr T
h_factor_gauss(T z, T p)
{
    return std::exp(-z * z / (2 * p * p));
}

// The factor of the rotation in the gravity of the galaxy at the height z
// (see traits.VHTraitMass): from its table at the n = consts[1] heights
// from 0 to zmax = consts[0], n node-wise parameters one after the other,
// linear between the heights and between the nodes; above zmax, the
// factor at zmax
template<typename T> constexpr T
h_factor_table(int rnidx, const T* rnodes, int nrnodes, T r, T z,
               const T* consts, const T* params)
{
    const T zmax = consts[0];
    const int n = static_cast<int>(consts[1]);
    // (a height that is not a number gives NaN, so that it is seen: its
    // conversion to int would be undefined)
    if (std::isnan(z))
        return z;
    const T u = std::min(std::abs(z) / zmax, T{1}) * (n - 1);
    const int k = std::min(static_cast<int>(u), n - 2);
    const T t = u - k;
    const T lo = nodewise(r, rnidx, rnodes, params, k * nrnodes, 1);
    const T hi = nodewise(r, rnidx, rnodes, params, (k + 1) * nrnodes, 1);
    return lo + t * (hi - lo);
}

// A factor that the velocity and the dispersion height traits share
// (HT_UID_*) at the height z: the default case of the switch of each
template<typename T> constexpr void
h_factor(
        T& out,
        int uid, const T* consts, const T* params,
        int rnidx, const T* rnodes, T r, T z)
{
    switch (uid)
    {
    case HT_UID_ONE:
        out = 1;
        break;
    case HT_UID_LINEAR:
        out = h_factor_linear(
                z, h_factor_param(rnidx, rnodes, r, consts, params));
        break;
    case HT_UID_EXP:
        out = h_factor_exponential(
                z, h_factor_param(rnidx, rnodes, r, consts, params));
        break;
    case HT_UID_GAUSS:
        out = h_factor_gauss(
                z, h_factor_param(rnidx, rnodes, r, consts, params));
        break;
    default:
        out = NAN;
        assert(false);
        break;
    }
}

template<typename T> constexpr void
vh_trait(
        T& out,
        int uid, const T* consts, const T* params,
        int rnidx, const T* rnodes, int nrnodes,
        T r, T z)
{
    switch (uid)
    {
    case VHT_UID_MASS:
        out = h_factor_table(rnidx, rnodes, nrnodes, r, z, consts, params);
        break;
    default:
        h_factor(out, uid, consts, params, rnidx, rnodes, r, z);
        break;
    }
}

// A dispersion polar trait: a shape (the dispersion has no traits of its
// own)
template<typename T> constexpr void
dp_trait(
        T& out,
        int uid, const T* consts, const T* params,
        int rnidx, const T* rnodes, int nrnodes,
        T x, T y, T r, T theta)
{
    (void)x;
    (void)y;
    p_trait_shape(
            out, uid, consts, params, rnidx, rnodes, nrnodes, r, theta);
}

// A dispersion height trait: a factor (the dispersion has no height
// traits of its own)
template<typename T> constexpr void
dh_trait(
        T& out,
        int uid, const T* consts, const T* params,
        int rnidx, const T* rnodes, int nrnodes,
        T r, T z)
{
    (void)nrnodes;
    h_factor(out, uid, consts, params, rnidx, rnodes, r, z);
}

} // namespace gbkfit
