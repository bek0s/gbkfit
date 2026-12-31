#pragma once

// The smooth bar

#include <algorithm>
#include <cmath>

#include "core/components/bar_args.hpp"
#include "core/components/disk_kinematics.hpp"
#include "core/components/grid_args.hpp"
#include "core/components/light.hpp"
#include "core/components/rings.hpp"
#include "core/components/trait_sums.hpp"
#include "core/constants.hpp"
#include "core/indices.hpp"
#include "core/sky.hpp"
#include "core/traits/factors.hpp"
#include "core/traits/uids.hpp"
#include "core/traits/velocity.hpp"

namespace gbkfit {

// The points of the light of a boxy bar on a line of sight (see
// gmodel_bar_sight_light): to 0.2% for profiles with a cusp, and to 0.01%
// of a flat one
constexpr int BAR_SIGHT_POINTS = 64;

// The most steps of the search for each end of a bar on a line of sight
// (see gmodel_bar_sight_end): 5 but for lines that graze it
constexpr int BAR_END_STEPS = 30;

// The radius s of a bar at the point (x, y) of its plane (see
// BarArgs::width), and its slopes along x and y (0 at the centre)
template<typename T>
struct BarRadius
{
    T s, dx, dy;
};

template<typename T> constexpr T
gmodel_bar_radius(T x, T y, const BarArgs<T>& a)
{
    const T yp = y / a.width[0];
    const T c = a.corners[0];
    if (c == 2)
        return std::sqrt(x * x + yp * yp);
    // (in units of the larger, whose power could be out of range)
    const T ax = std::abs(x), ay = std::abs(yp);
    const T hi = std::max(ax, ay);
    if (hi == 0)
        return 0;
    return hi * std::pow(1 + std::pow(std::min(ax, ay) / hi, c), 1 / c);
}

template<typename T> constexpr BarRadius<T>
gmodel_bar_radius_slopes(T x, T y, const BarArgs<T>& a)
{
    const T p = a.width[0];
    const T c = a.corners[0];
    const T s = gmodel_bar_radius(x, y, a);
    if (s == 0)
        return {s, 0, 0};
    if (c == 2)
        return {s, x / s, y / (p * p * s)};
    return {s, std::copysign(std::pow(std::abs(x) / s, c - 1), x),
            std::copysign(std::pow(std::abs(y) / (p * s), c - 1), y) / p};
}

// The point of the frame of a bar at the point (x, y, z) of the sky
template<typename T> constexpr void
gmodel_bar_point(T& x, T& y, T& z, const BarArgs<T>& a)
{
    const T* f = a.frame;
    const T sx = x - a.xpos[0], sy = y - a.ypos[0], sz = z;
    x = f[0] * sx + f[1] * sy + f[2] * sz;
    y = f[3] * sx + f[4] * sy + f[5] * sz;
    z = f[6] * sx + f[7] * sy + f[8] * sz;
}

// The density of a bar at the point (x, y, z) of its frame
template<typename T> constexpr T
gmodel_bar_density(T x, T y, T z, const BarArgs<T>& a)
{
    // (its term is within the sphere of radius rmax)
    const T rmax = a.profile.rmax;
    if (x * x + y * y + z * z > rmax * rmax)
        return 0;
    const T s = gmodel_bar_radius(x, y, a);
    return gmodel_profile_density(s * s, z, a.reach[0], a.profile);
}

// The projection of a bar (see BarArgs::projected). The line of sight
// through a pixel is the points u + t n of the frame of the bar, u that at
// the depth of its centre and n the direction away from the viewer. In
// the frame of an oval stretched to a sphere (its y over p and its z over
// q), its distance from the centre is |u x n| / |n|: m, the radius of the
// profile there, whose projection on it is S(m) / (q |n|), of the surface
// density S of the profile seen face-on.
template<typename T>
struct BarSight
{
    T ux, uy, uz, nx, ny, nz;
    // |n|, m and the t of the point nearest to the centre, in the frame of
    // the sphere
    T length, nearest, t;

    constexpr
    BarSight(T x, T y, const BarArgs<T>& a)
        : ux(x), uy(y), uz(0),
          nx(a.frame[2]), ny(a.frame[5]), nz(a.frame[8])
    {
        gmodel_bar_point(ux, uy, uz, a);
        const T p = a.width[0], q = a.height[0];
        const T vx = ux, vy = uy / p, vz = uz / q;
        const T mx = nx, my = ny / p, mz = nz / q;
        const T n2 = mx * mx + my * my + mz * mz;
        const T cx = vy * mz - vz * my;
        const T cy = vz * mx - vx * mz;
        const T cz = vx * my - vy * mx;
        length = std::sqrt(n2);
        nearest = std::sqrt((cx * cx + cy * cy + cz * cz) / n2);
        t = -(vx * mx + vy * my + vz * mz) / n2;
    }
};

// Where the line of sight of a boxy bar enters (side -1) or leaves (1) the
// body of the radius end of its profile, in t of the line (see BarSight):
// by the steps of Newton from outside it, which cannot pass the edge of a
// convex body. False if it passes beside the body.
template<typename T> constexpr bool
gmodel_bar_sight_end(
        const BarSight<T>& l, int side, T end, const BarArgs<T>& a, T& t)
{
    const T q2 = a.height[0] * a.height[0];
    t = side * end * std::max(a.reach[0], a.height[0]);
    for (int i = 0; i < BAR_END_STEPS; ++i)
    {
        const T z = l.uz + t * l.nz;
        const auto r = gmodel_bar_radius_slopes(
                l.ux + t * l.nx, l.uy + t * l.ny, a);
        const T m = std::sqrt(r.s * r.s + z * z / q2);
        // (as good as at the edge)
        if (!(m > end * (1 + T(1e-6))))
            return true;
        const T slope = (r.s * (r.dx * l.nx + r.dy * l.ny) + z * l.nz / q2)
                / m;
        if (!(slope * side > 0))
            return false;
        t -= (m - end) / slope;
    }
    return true;
}

// The light of a boxy bar on a line of sight, its density added up from
// where the line enters its body to where it leaves it: at t = t0 + w
// sinh(v) of the line, t0 the point nearest to the centre and w its
// distance, which crowd the points where a cusp is, for v at even steps of
// x in (-1, 1) of a cubic that is flat at both ends, where the density of
// a body with an edge starts
template<typename T> constexpr T
gmodel_bar_sight_light(const BarSight<T>& l, const BarArgs<T>& a)
{
    const T end = gmodel_profile_end(a.profile);
    const T amplitude = a.profile.terms[0], scale = a.profile.terms[1];
    T t1 = 0, t2 = 0;
    if (!gmodel_bar_sight_end(l, -1, end, a, t1)
            || !gmodel_bar_sight_end(l, 1, end, a, t2) || !(t2 > t1))
        return 0;
    const T q2 = a.height[0] * a.height[0];
    const T t0 = std::min(std::max(l.t, t1), t2);
    const T w = std::max(l.nearest, end * T(1e-6)) / l.length;
    const T v1 = std::asinh((t1 - t0) / w);
    const T v2 = std::asinh((t2 - t0) / w);
    T sum = 0;
    for (int i = 0; i < BAR_SIGHT_POINTS; ++i)
    {
        const T x = (2 * i + 1) / T(BAR_SIGHT_POINTS) - 1;
        const T e = std::exp((v1 + v2) / 2
                + (v2 - v1) / 4 * (3 * x - x * x * x));
        const T t = t0 + w * (e - 1 / e) / 2;
        const T z = l.uz + t * l.nz;
        const T s = gmodel_bar_radius(l.ux + t * l.nx, l.uy + t * l.ny, a);
        const T m = std::sqrt(s * s + z * z / q2);
        sum += gmodel_profile_term(m / scale, a.profile) * (e + 1 / e)
                * (1 - x * x);
    }
    return amplitude * sum * w * (v2 - v1) * 3 / (4 * T(BAR_SIGHT_POINTS));
}

// The surface density of the projection of a bar on the sky at the point
// (x, y) of it
template<typename T> constexpr T
gmodel_bar_surface_density(T x, T y, const BarArgs<T>& a)
{
    const BarSight<T> sight(x, y, a);
    if (a.corners[0] != 2)
        return gmodel_bar_sight_light(sight, a);
    return gmodel_profile_surface_density(sight.nearest, T{0}, a.profile)
            / (a.height[0] * sight.length);
}

// The radius and the azimuth of the dispersion traits (and of the
// coefficients of line opacity) of a bar at the point (x, y, z) of its
// frame, of the radius s in its plane
template<typename T>
struct BarShell
{
    T r, theta;

    constexpr
    BarShell(T x, T y, T z, T s)
        : r(std::sqrt(s * s + z * z)), theta(std::atan2(y, x)) {}
};

// The mean velocity and the dispersion on the line of sight of the stars
// of a bar at the point (x, y, z) of its frame (see BarArgs::pattern), and
// the mean velocity as a vector of its frame
template<typename T> constexpr void
gmodel_bar_kinematics(
        T x, T y, T z, const BarArgs<T>& a, T& velocity, T& dispersion,
        T* vector)
{
    const auto plane = gmodel_bar_radius_slopes(x, y, a);
    const BarShell<T> shell(x, y, z, plane.s);
    const T cos_t = std::cos(shell.theta), sin_t = std::sin(shell.theta);

    // The stream along the curves of a constant s, and the turn of the bar
    const T stream = a.width[0]
            * gmodel_traits_sum<vp_trait<T>, vh_trait<T>>(
                    a.vpt, a.vht, ring_index(plane.s, a.nrnodes, a.rnodes),
                    a.rnodes, a.nrnodes, plane.s * cos_t, plane.s * sin_t,
                    plane.s, shell.theta, z, Unprojected{});
    vector[0] = -stream * plane.dy - a.pattern[0] * y;
    vector[1] = stream * plane.dx + a.pattern[0] * x;
    vector[2] = 0;

    // The line of sight in the frame of the bar
    const T nx = a.frame[2], ny = a.frame[5], nz = a.frame[8];
    velocity = a.vsys[0] + vector[0] * nx + vector[1] * ny;

    // The dispersion along each axis of the bar
    T sums[DPT_DIRECTION_ACROSS + 1] = {};
    gmodel_traits_each<dp_trait<T>, dh_trait<T>>(
            [&](int i, T value) {
                sums[a.dpt_directions ? a.dpt_directions[i]
                                      : DPT_DIRECTION_ISO] += value;
            },
            a.dpt, a.dht, ring_index(shell.r, a.nrnodes, a.rnodes),
            a.rnodes, a.nrnodes, shell.r * cos_t, shell.r * sin_t, shell.r,
            shell.theta, T{0}, Unprojected{});
    const T iso = sums[DPT_DIRECTION_ISO];
    if (!a.dpt_directions) {
        dispersion = std::abs(iso);
        return;
    }
    const T along = (iso + sums[DPT_DIRECTION_ALONG]) * nx;
    const T across = (iso + sums[DPT_DIRECTION_ACROSS]) * ny;
    const T vertical = (iso + sums[DPT_DIRECTION_VER]) * nz;
    dispersion = std::sqrt(
            along * along + across * across + vertical * vertical);
}

// A vector of the frame of a bar as a vector of the grid g (see
// GridArgs::vvec_cmp)
template<typename T> constexpr void
gmodel_bar_vector_to_grid(T* v, const BarArgs<T>& a, const GridArgs<T>& g)
{
    const T* f = a.frame;
    const T x = v[0], y = v[1], z = v[2];
    v[0] = f[0] * x + f[3] * y + f[6] * z;
    v[1] = f[1] * x + f[4] * y + f[7] * z;
    v[2] = f[2] * x + f[5] * y + f[8] * z;
    transform_rh_rotate_z(
            v[0], v[1], v[0], v[1], -g.spat_rota * DEG_TO_RAD<T>);
}

// Evaluate the voxel (x, y, z) of a thick smooth bar: its density at the
// point of the voxel times the depth of the voxel is its light, with its
// kinematics there, if any (see gmodel_smspheroid_evaluate_voxel)
template<Output Out, typename T, typename LightT>
constexpr void
gmodel_smbar_evaluate_voxel(
        int x, int y, int z, const BarArgs<T>& a, const GridArgs<T>& g,
        const FieldsArgs<T>& f, const LightT& light)
{
    T xn, yn, zn;
    gmodel_voxel_to_sky(x, y, z, g, xn, yn, zn);
    gmodel_bar_point(xn, yn, zn, a);
    T rvalue = gmodel_bar_density(xn, yn, zn, a);
    if (!rvalue)
        return;
    rvalue *= gmodel_plane_length(z, g);

    T vvalue = 0, dvalue = 0;
    T vvec[3] = {0, 0, 0};
    if (a.vpt.uids) {
        gmodel_bar_kinematics(xn, yn, zn, a, vvalue, dvalue, vvec);
        if (g.vvec_cmp)
            gmodel_bar_vector_to_grid(vvec, a, g);
    }
    gmodel_volume_write<Out>(
            x, y, z, rvalue, vvalue, vvec, dvalue, g, f, light);
    if (Out == Output::Fields && a.opt.uids) {
        const BarShell<T> shell(
                xn, yn, zn, gmodel_bar_radius(xn, yn, a));
        gmodel_line_opacity_fields_write(
                index_3d_to_1d(x, y, z, g.spat_size[0], g.spat_size[1]),
                rvalue, ring_index(shell.r, a.nrnodes, a.rnodes),
                shell.r * std::cos(shell.theta),
                shell.r * std::sin(shell.theta), shell.r, shell.theta, a, g,
                f);
    }
}

// Evaluate the pixel (x, y) of the projection of a thick smooth bar, on a
// grid without a depth axis (see gmodel_smspheroid_evaluate_pixel)
template<typename T, typename LightT>
constexpr void
gmodel_smbar_evaluate_pixel(
        int x, int y, const BarArgs<T>& a, const GridArgs<T>& g,
        const LightT& light)
{
    T xn, yn;
    gmodel_pixel_to_sky(x, y, g, xn, yn);
    const T rvalue = gmodel_bar_surface_density(xn, yn, a);
    if (!rvalue)
        return;
    const T vvec[3] = {0, 0, 0};
    gmodel_volume_write<Output::Light>(
            x, y, 0, rvalue, T{0}, vvec, T{0}, g, FieldsArgs<T>{}, light);
}

// Evaluate the spaxel (x, y) of a thin smooth bar, on a grid with a depth
// axis or without one. Its light is its surface density where the line of
// sight crosses its plane, over the area of the sky that a unit of its area
// covers, |cos incl| (as of a flat disk, see gmodel_smdisk_evaluate_ring).
template<Output Out, typename T, typename LightT>
constexpr void
gmodel_smbar_evaluate_layer(
        int x, int y, const BarArgs<T>& a, const GridArgs<T>& g,
        const FieldsArgs<T>& f, const LightT& light)
{
    // The point at the depth of its centre, and from there along the line
    // of sight to its plane
    T xn, yn, zn = 0;
    gmodel_pixel_to_sky(x, y, g, xn, yn);
    gmodel_bar_point(xn, yn, zn, a);
    const T cos_incl = a.frame[8];
    const T depth = -zn / cos_incl;
    xn += depth * a.frame[2];
    yn += depth * a.frame[5];

    // (on a grid with a depth axis, as far as the largest outline of its
    // shape within rmax, see gmodel_profile_density)
    const T s = gmodel_bar_radius(xn, yn, a);
    if (!a.projected && s > a.profile.rmax / a.reach[0])
        return;
    const T rvalue = gmodel_profile_surface_density(s, T{0}, a.profile)
            / std::abs(cos_incl);
    if (!rvalue)
        return;

    T vvalue = 0, dvalue = 0;
    T vvec[3] = {0, 0, 0};
    if (a.vpt.uids) {
        gmodel_bar_kinematics(xn, yn, T{0}, a, vvalue, dvalue, vvec);
        if (g.vvec_cmp)
            gmodel_bar_vector_to_grid(vvec, a, g);
    }
    const T pz = a.projected ? T{0} : gmodel_depth_to_plane(depth, g);
    gmodel_layer_write<Out>(
            x, y, pz, rvalue, vvalue, vvec, dvalue, g, light);
    if constexpr (Out == Output::Fields)
        gmodel_layer_fields_write(x, y, rvalue, vvalue, dvalue, pz, g, f);
}

} // namespace gbkfit
