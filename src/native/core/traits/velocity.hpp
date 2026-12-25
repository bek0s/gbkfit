#pragma once

// The velocity traits

#include <cassert>
#include <cmath>

#include "core/constants.hpp"
#include "core/math/basics.hpp"
#include "core/traits/nodes.hpp"
#include "core/traits/polar.hpp"
#include "core/traits/uids.hpp"

namespace gbkfit {

// The speeds of the velocity polar traits along their directions (see
// vp_disk_project): v, the speed parameter of each, is its asymptotic or
// maximum speed

template<typename T> constexpr void
vp_trait_arctan(T& out, T r, const T* params)
{
    T rt = params[0];
    T v = params[1];
    // Expect rt > 0
    out = v * (2/PI<T>) * std::atan(r/rt);
}

template<typename T> constexpr void
vp_trait_boissier(T& out, T r, const T* params)
{
    T rt = params[0];
    T v = params[1];
    // Expect rt > 0
    out =  v * (1 - std::exp(-r/rt));
}

template<typename T> constexpr void
vp_trait_epinat(T& out, T r, const T* params)
{
    T rt = params[0];
    T v = params[1];
    T a = params[2];
    T g = params[3];
    // Expect rt > 0
    out = v * std::pow(r/rt, g) / (1 + std::pow(r/rt, a));
}

template<typename T> constexpr void
vp_trait_lramp(T& out, T r, const T* params)
{
    T rt = params[0];
    T v = params[1];
    out = r < rt ? v * r/rt : v;
}

template<typename T> constexpr void
vp_trait_tanh(T& out, T r, const T* params)
{
    T rt = params[0];
    T v = params[1];
    // Expect rt > 0
    out = v * std::tanh(r/rt);
}

template<typename T> constexpr void
vp_trait_polyex(T& out, T r, const T* params)
{
    T rt = params[0];
    T v = params[1];
    T a = params[2];
    // Expect rt > 0
    out = v * (1 - std::exp(-r/rt)) * (1 + a * r/rt);
}

template<typename T> constexpr void
vp_trait_rix(T& out, T r, const T* params)
{
    T rt = params[0];
    T v = params[1];
    T b = params[2];
    T g = params[3];
    // Expect rt > 0, g > 0
    out = v * std::pow(1 + r/rt, b) * std::pow(1 + std::pow(r/rt, -g), -1/g);
}

// Courteau (1997): v (1 + x)^b / (1 + x^g)^(1 / g), with x = rt / r (0
// at the centre)
template<typename T> constexpr void
vp_trait_courteau(T& out, T r, const T* params)
{
    T rt = params[0];
    T v = params[1];
    T b = params[2];
    T g = params[3];
    const T x = rt / r;
    out = r > 0
            ? v * std::pow(1 + x, b) / std::pow(1 + std::pow(x, g), 1 / g)
            : 0;
}

// Brandt (1960): v (r / rt) / (1/3 + 2/3 (r / rt)^n)^(3 / (2 n)), with
// its maximum v at rt
template<typename T> constexpr void
vp_trait_brandt(T& out, T r, const T* params)
{
    T rt = params[0];
    T v = params[1];
    T n = params[2];
    const T x = r / rt;
    out = v * x
            / std::pow(T{1} / 3 + T{2} / 3 * std::pow(x, n), 3 / (2 * n));
}

// A pseudo-isothermal sphere: v sqrt(1 - atan(u) / u), with u = r / rt,
// the core radius rt and the asymptotic speed v (0 at the centre). Near
// the centre, where 1 - atan(u) / u loses its precision (and can round
// below 0), by its series u^2 / 3 - u^4 / 5 + ... + u^14 / 15: below
// u = 0.1, the next term is 2e-15 of the sum, and the formula is exact
// to 3e-14 there.
template<typename T> constexpr void
vp_trait_iso(T& out, T r, const T* params)
{
    T rt = params[0];
    T v = params[1];
    const T u = r / rt;
    const T u2 = u * u;
    const T g = std::abs(u) < T{0.1}
            ? u2 * (T{1} / 3 - u2 * (T{1} / 5 - u2 * (T{1} / 7
              - u2 * (T{1} / 9 - u2 * (T{1} / 11 - u2 * (T{1} / 13
              - u2 / 15))))))
            : 1 - std::atan(u) / u;
    out = v * std::sqrt(g);
}

// The shape of the rotation curve of an NFW halo of scale radius rt, with
// its maximum v (at 2.1626 rt): v sqrt(f(r / rt) / f_max), with f(u) =
// (ln(1 + u) - u / (1 + u)) / u (0 at the centre). Near the centre, where
// the difference loses its precision, by its series u / 2 - 2 u^2 / 3 +
// 3 u^3 / 4 - 4 u^4 / 5.
template<typename T> constexpr void
vp_trait_nfw(T& out, T r, const T* params)
{
    constexpr T F_MAX = T{0.21621659550187317};
    T rt = params[0];
    T v = params[1];
    const T u = r / rt;
    const T f = u < T{0.01}
            ? u * (T{1} / 2 - u * (T{2} / 3 - u * (T{3} / 4 - u * T{4} / 5)))
            : (std::log1p(u) - u / (1 + u)) / u;
    out = u > 0 ? v * std::sqrt(f / F_MAX) : 0;
}

// A speed given at the subnodes and beyond the last, at the radii
// consts[1 ... consts[0]] of the tail of the component (params: its
// values at the subnodes, then at those radii; e.g. the rotation of the
// mass of its galaxy, see traits.VPTraitMass): linear between them, and
// beyond the last radius, its value there
template<typename T> constexpr void
vp_trait_table(
        T& out,
        int rnidx, const T* rnodes, int nrnodes, T r,
        const T* consts, const T* params)
{
    const int n = nrnodes - 1;
    if (!(r > rnodes[n])) {
        out = nodewise(r, rnidx, rnodes, params, 0, 1);
        return;
    }
    const int ntail = std::rint(consts[0]);
    const T* radii = consts + 1;
    const T* values = params + nrnodes;
    T r0 = rnodes[n], v0 = params[n];
    for (int i = 0; i < ntail; ++i) {
        if (r < radii[i]) {
            out = v0 + (r - r0) * (values[i] - v0) / (radii[i] - r0);
            return;
        }
        r0 = radii[i];
        v0 = values[i];
    }
    out = v0;
}

// The speed v within the two opposite wedges of the full width s centred
// at the azimuths p and p + 180 degrees, 0 outside
template<typename T> constexpr void
vp_trait_wedge(T& out, T theta, const T* params)
{
    T v = params[0];
    T p = params[1] * DEG_TO_RAD<T>;
    T s = params[2] * DEG_TO_RAD<T>;
    out = std::abs(std::cos(theta - p)) >= std::cos(s * T{0.5}) ? v : 0;
}

// The flow of the speed v along the axis of a bar at the azimuth p, away
// from its centre, within the strip of the full width s along the axis:
// its parts v_x and v_y along the azimuths 0 and 90 degrees, v sign(x)
// (cos(p), sin(p)) where |y| < s / 2, x along the axis and y across it,
// 0 outside
template<typename T> constexpr void
bar_flow(T& vx, T& vy, T v, T p, T s, T r, T theta)
{
    T x = r * std::cos(theta - p);
    T y = r * std::sin(theta - p);
    T flow = std::abs(y) < s * T{0.5} ? v * sign(x) : 0;
    vx = flow * std::cos(p);
    vy = flow * std::sin(p);
}

// The flow along a bar (see bar_flow) of the speed v = params[0] at the
// azimuth p = params[1] in the strip of the width s = params[2]: its parts
// v_x and v_y (see vp_trait_plane_x; vp_trait_bar gives v_y)
template<typename T> constexpr void
vp_trait_bar_plane(T& vx, T& vy, T r, T theta, const T* params)
{
    T v = params[0];
    T p = params[1] * DEG_TO_RAD<T>;
    T s = params[2];
    bar_flow(vx, vy, v, p, s, r, theta);
}

template<typename T> constexpr void
vp_trait_bar(T& out, T r, T theta, const T* params)
{
    T vx = 0;
    vp_trait_bar_plane(vx, out, r, theta, params);
}

// A flow along a bar (see bar_flow) of the speed v(|x|) at the distance
// |x| along its axis, of the values params[2 + i] at the distances
// rnodes[i] (interpolated linearly), and beyond the last, that there (see
// nodewise): its parts v_x and v_y
template<typename T> constexpr void
vp_trait_nw_bar_plane(
        T& vx, T& vy,
        const T* rnodes, int nrnodes, T r, T theta, const T* params)
{
    T p = params[0] * DEG_TO_RAD<T>;
    T s = params[1];
    T d = std::abs(r * std::cos(theta - p));
    vx = vy = 0;
    int index = 1;
    while (index < nrnodes - 1 && d >= rnodes[index])
        ++index;
    T v = nodewise(d, index, rnodes, params, 2, 1);
    bar_flow(vx, vy, v, p, s, r, theta);
}

template<typename T> constexpr void
vp_trait_nw_bar(
        T& out, const T* rnodes, int nrnodes, T r, T theta, const T* params)
{
    T vx = 0;
    vp_trait_nw_bar_plane(vx, out, rnodes, nrnodes, r, theta, params);
}

// The velocity of a spiral density wave of m = consts[0] arms (see
// traits.VPTraitSpiral), v_R = a_R cos(phi) and v_t = a_t sin(phi), phi =
// m (theta - p) - f, of p = params[0] and the tables a_R, a_t and f at the
// subnodes, after the consts[1] parameters that are not node-wise: its
// parts along the azimuths 0 and 90 degrees, v_x = v_R cos(theta) - v_t
// sin(theta) and v_y = v_R sin(theta) + v_t cos(theta)
template<typename T> constexpr void
vp_trait_spiral_plane(
        T& vx, T& vy,
        int rnidx, const T* rnodes, int nrnodes, T r, T theta,
        const T* consts, const T* params)
{
    int m = std::rint(consts[0]);
    int offset = std::rint(consts[1]);
    T p = params[0] * DEG_TO_RAD<T>;
    T ar = nodewise(r, rnidx, rnodes, params, offset, 1);
    T at = nodewise(r, rnidx, rnodes, params, offset + nrnodes, 1);
    T f = nodewise(r, rnidx, rnodes, params, offset + 2 * nrnodes, 1);
    T phi = m * (theta - p) - f;
    T vr = ar * std::cos(phi);
    T vt = at * std::sin(phi);
    vx = vr * std::cos(theta) - vt * std::sin(theta);
    vy = vr * std::sin(theta) + vt * std::cos(theta);
}

template<typename T> constexpr void
vp_trait_spiral(
        T& out,
        int rnidx, const T* rnodes, int nrnodes, T r, T theta,
        const T* consts, const T* params)
{
    T vx = 0;
    vp_trait_spiral_plane(
            vx, out, rnidx, rnodes, nrnodes, r, theta, consts, params);
}

// The speed of a velocity polar trait along its direction
template<typename T> constexpr void
vp_trait(
        T& out,
        int uid, const T* consts, const T* params,
        int rnidx, const T* rnodes, int nrnodes,
        T x, T y, T r, T theta)
{
    (void)x;
    (void)y;

    switch (uid)
    {
    case VPT_UID_ARCTAN:
        vp_trait_arctan(
                out, r, params);
        break;
    case VPT_UID_BOISSIER:
        vp_trait_boissier(
                out, r, params);
        break;
    case VPT_UID_EPINAT:
        vp_trait_epinat(
                out, r, params);
        break;
    case VPT_UID_LRAMP:
        vp_trait_lramp(
                out, r, params);
        break;
    case VPT_UID_TANH:
        vp_trait_tanh(
                out, r, params);
        break;
    case VPT_UID_POLYEX:
        vp_trait_polyex(
                out, r, params);
        break;
    case VPT_UID_RIX:
        vp_trait_rix(
                out, r, params);
        break;
    case VPT_UID_COURTEAU:
        vp_trait_courteau(
                out, r, params);
        break;
    case VPT_UID_BRANDT:
        vp_trait_brandt(
                out, r, params);
        break;
    case VPT_UID_ISO:
        vp_trait_iso(
                out, r, params);
        break;
    case VPT_UID_NFW:
        vp_trait_nfw(
                out, r, params);
        break;
    case VPT_UID_TABLE:
        vp_trait_table(
                out, rnidx, rnodes, nrnodes, r, consts, params);
        break;
    case VPT_UID_WEDGE:
        vp_trait_wedge(
                out, theta, params);
        break;
    case VPT_UID_BAR:
        vp_trait_bar(
                out, r, theta, params);
        break;
    case VPT_UID_NW_BAR:
        vp_trait_nw_bar(
                out, rnodes, nrnodes, r, theta, params);
        break;
    case VPT_UID_SPIRAL:
        vp_trait_spiral(
                out, rnidx, rnodes, nrnodes, r, theta, consts, params);
        break;
    // (the shapes that it takes, alone: see p_trait_shape)
    case PT_UID_UNIFORM:
        p_trait_uniform(
                out, params);
        break;
    case PT_UID_NW_UNIFORM:
        p_trait_nw_uniform(
                out, rnidx, rnodes, r, params);
        break;
    case PT_UID_NW_HARMONIC:
        p_trait_nw_harmonic(
                out, rnidx, rnodes, nrnodes, r, theta, consts, params);
        break;
    default:
        out = NAN;
        assert(false);
        break;
    }
}

// The part v_x, along the azimuth 0, of the velocity of a planar velocity
// polar trait (see VPT_DIRECTION_PLANE; vp_trait gives its part v_y), and
// 0 of the others: for the velocities as vectors (see vp_disk_vector)
template<typename T> constexpr void
vp_trait_plane_x(
        T& out,
        int uid, const T* consts, const T* params,
        int rnidx, const T* rnodes, int nrnodes,
        T x, T y, T r, T theta)
{
    (void)x;
    (void)y;
    T vy = 0;
    switch (uid)
    {
    case VPT_UID_BAR:
        vp_trait_bar_plane(out, vy, r, theta, params);
        break;
    case VPT_UID_NW_BAR:
        vp_trait_nw_bar_plane(out, vy, rnodes, nrnodes, r, theta, params);
        break;
    case VPT_UID_SPIRAL:
        vp_trait_spiral_plane(
                out, vy, rnidx, rnodes, nrnodes, r, theta, consts, params);
        break;
    default:
        out = 0;
        break;
    }
}

// The line-of-sight velocity of the speed v of a velocity polar trait of
// a disk of inclination incl, at the radius r, the azimuth theta and the
// height z of the disk, by the direction of the speed: tangential, v
// cos(theta) sin(incl); radial (positive outwards, in the plane), v
// sin(theta) sin(incl); vertical (positive along z), v cos(incl); away
// from the midplane (along z, on both faces), v sign(z) cos(incl), 0 at
// the midplane; outward (from the centre, along the radius of the
// sphere, sqrt(r^2 + z^2): away from the plane on either side), v (r
// sin(theta) sin(incl) + z cos(incl)) / sqrt(r^2 + z^2); the line of
// sight, v; or for a planar trait (a velocity in the plane), whose v is
// its part along the azimuth 90 degrees, v sin(incl). The tangential and
// radial directions are undefined on the axis, and the outward one at
// the centre, where the velocity is 0.
template<typename T> constexpr T
vp_disk_project(T v, int direction, T r, T theta, T z, T incl)
{
    switch (direction)
    {
    case VPT_DIRECTION_TAN:
        return r == 0 ? 0 : v * (std::cos(theta) * std::sin(incl));
    case VPT_DIRECTION_RAD:
        return r == 0 ? 0 : v * (std::sin(theta) * std::sin(incl));
    case VPT_DIRECTION_VER:
        return v * std::cos(incl);
    case VPT_DIRECTION_AWAY:
        return v * sign(z) * std::cos(incl);
    case VPT_DIRECTION_OUT: {
        const T radius = std::sqrt(r * r + z * z);
        return radius == 0 ? 0 : v * (
                (r * std::sin(theta) * std::sin(incl) + z * std::cos(incl))
                / radius);
    }
    case VPT_DIRECTION_LOS:
        return v;
    case VPT_DIRECTION_PLANE:
        return v * std::sin(incl);
    default:
        assert(false);
        return NAN;
    }
}

// The velocity of the speed v of a velocity polar trait of a disk (see
// vp_disk_project), at the radius r, the azimuth theta and the height z of
// the disk, as a vector of its frame (x and y in its plane, theta from x,
// z along its spin axis), added to out, by the direction of the speed:
// tangential, v (-sin(theta), cos(theta), 0); radial, v (cos(theta),
// sin(theta), 0); vertical, v (0, 0, 1); away from the midplane, v (0, 0,
// sign(z)); outward, v (r cos(theta), r sin(theta), z) / sqrt(r^2 + z^2);
// the line of sight, v (0, sin(incl), cos(incl)), along which
// vp_disk_project projects them all. A planar trait gives its parts in
// the plane instead (see vp_trait_plane_x).
template<typename T> constexpr void
vp_disk_vector(T* out, T v, int direction, T r, T theta, T z, T incl)
{
    switch (direction)
    {
    case VPT_DIRECTION_TAN:
        if (r != 0) {
            out[0] -= v * std::sin(theta);
            out[1] += v * std::cos(theta);
        }
        break;
    case VPT_DIRECTION_RAD:
        if (r != 0) {
            out[0] += v * std::cos(theta);
            out[1] += v * std::sin(theta);
        }
        break;
    case VPT_DIRECTION_VER:
        out[2] += v;
        break;
    case VPT_DIRECTION_AWAY:
        out[2] += v * sign(z);
        break;
    case VPT_DIRECTION_OUT: {
        const T radius = std::sqrt(r * r + z * z);
        if (radius != 0) {
            out[0] += v * r * std::cos(theta) / radius;
            out[1] += v * r * std::sin(theta) / radius;
            out[2] += v * z / radius;
        }
        break;
    }
    case VPT_DIRECTION_LOS:
        out[1] += v * std::sin(incl);
        out[2] += v * std::cos(incl);
        break;
    default:
        assert(false);
        out[0] = out[1] = out[2] = NAN;
        break;
    }
}

// The line-of-sight velocity of the speed v of a velocity polar trait of
// a cone of inclination incl, at the point (x, y, z) of its frame (the
// frame of a thick disk whose spin axis is the axis of the cone) at the
// distance r from its apex, by the direction of the speed: tangential
// (around the axis), v x sin(incl) / R, R the distance from the axis
// (v cos(theta) sin(incl), as on a disk); or outward (from the apex),
// v (y sin(incl) + z cos(incl)) / r. The tangential direction is
// undefined on the axis, and the outward one at the apex, where the
// velocity is 0.
template<typename T> constexpr T
vp_cone_project(T v, int direction, T x, T y, T z, T r, T incl)
{
    switch (direction)
    {
    case VPT_DIRECTION_TAN: {
        const T radius = std::sqrt(x * x + y * y);
        return radius == 0 ? 0 : v * (x * std::sin(incl) / radius);
    }
    case VPT_DIRECTION_OUT:
        return r == 0
                ? 0 : v * ((y * std::sin(incl) + z * std::cos(incl)) / r);
    default:
        assert(false);
        return NAN;
    }
}

// The velocity of the speed v of a velocity polar trait of a cone (see
// vp_cone_project) at the point (x, y, z) of its frame, at the distance r
// from its apex, as a vector of its frame, added to out: tangential, v
// (-y, x, 0) / R; outward, v (x, y, z) / r
template<typename T> constexpr void
vp_cone_vector(T* out, T v, int direction, T x, T y, T z, T r)
{
    switch (direction)
    {
    case VPT_DIRECTION_TAN: {
        const T radius = std::sqrt(x * x + y * y);
        if (radius != 0) {
            out[0] -= v * y / radius;
            out[1] += v * x / radius;
        }
        break;
    }
    case VPT_DIRECTION_OUT:
        if (r != 0) {
            out[0] += v * x / r;
            out[1] += v * y / r;
            out[2] += v * z / r;
        }
        break;
    default:
        assert(false);
        out[0] = out[1] = out[2] = NAN;
        break;
    }
}

} // namespace gbkfit
