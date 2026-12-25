#pragma once

// The selection traits

#include <cassert>
#include <cmath>

#include "core/constants.hpp"
#include "core/math/basics.hpp"
#include "core/traits/nodes.hpp"
#include "core/traits/uids.hpp"

namespace gbkfit {

// 1 for the angles theta within s / 2 of p, 0 for the others. Any angle
// range works (e.g. the clouds of mcdisk are in [0, 2 pi), the smooth
// disk in [-pi, pi]).
template<typename T> constexpr void
azrange(T& out, T theta, T p, T s)
{
    out = std::abs(wrap_angle(theta - p)) < s * T{0.5} ? 1 : 0;
}

template<typename T> constexpr void
sp_trait_azrange(T& out, T theta, const T* params)
{
    T p = params[0] * DEG_TO_RAD<T>;
    T s = params[1] * DEG_TO_RAD<T>;
    azrange(out, theta, p, s);
}

// 1 for the radii from rmin (inclusive) to rmax (exclusive), 0 for the
// others (e.g. an inner hole or an outer edge)
template<typename T> constexpr void
sp_trait_rrange(T& out, T r, const T* params)
{
    out = r >= params[0] && r < params[1] ? 1 : 0;
}

template<typename T> constexpr void
sp_trait_nw_azrange(
        T& out,
        int rnidx, const T* rnodes, int nrnodes, T r, T theta,
        const T* params)
{
    T p = nodewise(r, rnidx, rnodes, params,       0, 1) * DEG_TO_RAD<T>;
    T s = nodewise(r, rnidx, rnodes, params, nrnodes, 1) * DEG_TO_RAD<T>;
    azrange(out, theta, p, s);
}

template<typename T> constexpr void
sp_trait(
        T& out,
        int uid, const T* consts, const T* params,
        int rnidx, const T* rnodes, int nrnodes,
        T x, T y, T r, T theta)
{
    (void)consts;
    (void)x;
    (void)y;

    switch (uid)
    {
    case SPT_UID_AZRANGE:
        sp_trait_azrange(
                out, theta, params);
        break;
    case SPT_UID_RRANGE:
        sp_trait_rrange(
                out, r, params);
        break;
    case SPT_UID_NW_AZRANGE:
        sp_trait_nw_azrange(
                out, rnidx, rnodes, nrnodes, r, theta, params);
        break;
    default:
        out = NAN;
        assert(false);
        break;
    }
}

} // namespace gbkfit
