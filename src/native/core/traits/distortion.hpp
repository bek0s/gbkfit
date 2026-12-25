#pragma once

// The vertical distortion traits

#include <algorithm>
#include <cassert>
#include <cmath>

#include "core/constants.hpp"
#include "core/traits/nodes.hpp"
#include "core/traits/polar.hpp"
#include "core/traits/uids.hpp"

namespace gbkfit {

// The vertical distortion traits: a displacement of the midplane, within
// zmax (consts[0]) of the plane of the galaxy: a larger one is limited to
// zmax (the other constants are those of the trait)
template<typename T> constexpr void
zp_trait(
        T& out,
        int uid, const T* consts, const T* params,
        int rnidx, const T* rnodes, int nrnodes,
        T x, T y, T r, T theta)
{
    (void)x;
    (void)y;

    // (the shapes that it takes, alone, as vp_trait)
    switch (uid)
    {
    case PT_UID_NW_UNIFORM:
        p_trait_nw_uniform(
                out, rnidx, rnodes, r, params);
        break;
    case PT_UID_NW_HARMONIC:
        p_trait_nw_harmonic(
                out, rnidx, rnodes, nrnodes, r, theta, consts + 1, params);
        break;
    default:
        out = NAN;
        assert(false);
        break;
    }
    const T zmax = consts[0];
    out = std::min(std::max(out, -zmax), zmax);
}

// The derivatives with the radius and the azimuth of the displacement value
// of a vertical distortion trait (see zp_trait) at (r, theta), in the ring
// rnidx: of a(r) cos(m (theta - p(r))) of a harmonic one, of a(r) of a
// uniform one (a and p node-wise, see nodewise_slope), and 0 where zmax
// limits it
template<typename T> constexpr void
zp_trait_slopes(
        T& dr, T& dtheta, T value,
        int uid, const T* consts, const T* params,
        int rnidx, const T* rnodes, int nrnodes,
        T r, T theta)
{
    dr = dtheta = 0;
    if (!(std::abs(value) < consts[0]))
        return;
    switch (uid)
    {
    case PT_UID_NW_UNIFORM:
        dr = nodewise_slope(r, rnidx, rnodes, params, 0, 1);
        break;
    case PT_UID_NW_HARMONIC:
    {
        const int k = std::rint(consts[1]);
        const T da = nodewise_slope(r, rnidx, rnodes, params, 0, 1);
        if (!k) {
            dr = da;
            break;
        }
        const T a = nodewise(r, rnidx, rnodes, params, 0, 1);
        const T p = nodewise(r, rnidx, rnodes, params, nrnodes, 1)
                * DEG_TO_RAD<T>;
        const T dp = nodewise_slope(r, rnidx, rnodes, params, nrnodes, 1)
                * DEG_TO_RAD<T>;
        const T c = std::cos(k * (theta - p));
        const T s = std::sin(k * (theta - p));
        dr = da * c + a * k * dp * s;
        dtheta = - a * k * s;
        break;
    }
    default:
        dr = dtheta = NAN;
        assert(false);
        break;
    }
}

} // namespace gbkfit
