#pragma once

// The smooth spheroid

#include <algorithm>
#include <cmath>

#include "core/components/disk_kinematics.hpp"
#include "core/components/grid_args.hpp"
#include "core/components/light.hpp"
#include "core/components/rings.hpp"
#include "core/components/spheroid_args.hpp"
#include "core/components/trait_sums.hpp"
#include "core/constants.hpp"
#include "core/indices.hpp"
#include "core/sky.hpp"
#include "core/traits/factors.hpp"
#include "core/traits/uids.hpp"
#include "core/traits/velocity.hpp"

namespace gbkfit {

// The voxels of a spheroid whose centres are within
// SPHEROID_CENTRE_VOXELS voxel diagonals of its centre hold the mean of its
// density over the voxel, at the centres of SPHEROID_SUBGRID^3 equal
// parts of it, and the other voxels the density at their centre: the
// density can be infinite at the centre (e.g. a deprojected Sersic profile
// of n > 1), but not its mean over a voxel, which also keeps the light of
// a profile that peaks within a voxel. (Where the two meet, the light of a
// profile that is curved there differs, by the curvature times the square
// of the voxel: far enough from the centre that it is small.) The pixels
// of its projection do the same, over SPHEROID_SUBGRID^2 parts within as
// many pixel diagonals. Below the first point of its table, the table of
// a spheroid follows its slope down to SPHEROID_TABLE_DEPTH below it in
// ln u, and stays there (at the centre, u = 0).
constexpr int SPHEROID_SUBGRID = 8;
template<typename T> constexpr T SPHEROID_CENTRE_VOXELS = 3;
template<typename T> constexpr T SPHEROID_TABLE_DEPTH = 14;

// The table T of a spheroid at ln u (see SpheroidArgs::table):
// -infinity beyond its last point
template<typename T> constexpr T
gmodel_spheroid_table(T lnu, const SpheroidArgs<T>& a)
{
    const T zero = a.table_range[0];
    const T step = a.table_range[1];
    const T slope = a.table_range[2];
    // (the position in the table, in points; NaN for a u of NaN, which
    // the density then is)
    const T p = (lnu - zero) / step;
    if (!(p >= 0))
        return a.table[0] + slope * std::max(
                p * step, -SPHEROID_TABLE_DEPTH<T>);
    if (p >= a.ntable - 1)
        return p == a.ntable - 1 ? a.table[a.ntable - 1] : -T(INFINITY);
    const int i = int(p);
    const T t = p - i;
    return a.table[i] + t * (a.table[i + 1] - a.table[i]);
}

// The function f of the terms of a spheroid at u (see
// SpheroidArgs::function), with its table or without one (T = 0)
template<typename T> constexpr T
gmodel_spheroid_function(T u, bool table, const SpheroidArgs<T>& a)
{
    const T c = a.function[0];
    const T p = a.function[1];
    // (a Gaussian without logarithms; else ln u once, for T and u^p)
    if (!table && p == 2)
        return std::exp(-c * u * u);
    const T lnu = std::log(u);
    const T t = table ? gmodel_spheroid_table(lnu, a) : T{0};
    return std::exp(t - c * std::exp(p * lnu));
}

// The density of the sphere of the pieces of a spheroid (see
// SpheroidArgs::pieces) at the radius r: the exact Abel deprojection of
// their surface density S, -1/pi int_r^inf S'(R) / sqrt(R^2 - r^2) dR, the
// sum over the pieces beyond r of alpha K0 + beta K1 + gamma K2 between
// max(lo, r) and hi, S' = alpha + beta R + gamma R^2 on the piece, and K_n
// the antiderivative of R^n / sqrt(R^2 - r^2) (K0 = acosh(R / r), K1 =
// sqrt(R^2 - r^2), K2 = R K1 / 2 + r^2 K0 / 2; see
// mass._nodewise.NodewiseSigma): infinite at r = 0 where S falls there
template<typename T> constexpr T
gmodel_spheroid_pieces_density(T r, const SpheroidArgs<T>& a)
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

// The surface density S of the pieces of a spheroid (see
// SpheroidArgs::pieces) at the radius R (from 0)
template<typename T> constexpr T
gmodel_spheroid_pieces_surface_density(T R, const SpheroidArgs<T>& a)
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

// The density of a spheroid at the point (x, y, z) of its frame (see
// SpheroidArgs), of its pieces (a.npieces > 0) or its function
template<typename T> constexpr T
gmodel_spheroid_density(T x, T y, T z, const SpheroidArgs<T>& a)
{
    // (every term is within the sphere of radius rmax)
    const T R2 = x * x + y * y;
    if (R2 + z * z > a.rmax * a.rmax)
        return 0;
    T density = 0;
    for (int k = 0; k < a.nterms; ++k)
    {
        const T* term = a.terms + 3 * k;
        const T q = term[2];
        const T m = std::sqrt(R2 + z * z / (q * q));
        if (m > a.rmax / std::max(T{1}, q))
            continue;
        if (a.npieces)
            density += term[0] * gmodel_spheroid_pieces_density(
                    m / term[1], a);
        else
            density += term[0] * gmodel_spheroid_function(
                    m / term[1], a.ntable > 0, a);
    }
    return density;
}

// The surface density of the projection of a spheroid at the point (x,
// y) of the sky, x along its major axis and y along its minor axis (see
// SpheroidArgs::projected), of its pieces (a.npieces > 0) or its function
template<typename T> constexpr T
gmodel_spheroid_surface_density(T x, T y, const SpheroidArgs<T>& a)
{
    T density = 0;
    for (int k = 0; k < a.nterms; ++k)
    {
        const T* term = a.terms + 3 * k;
        const T m = std::sqrt(x * x + y * y / (term[2] * term[2]));
        if (a.npieces)
            density += term[0] * gmodel_spheroid_pieces_surface_density(
                    m / term[1], a);
        else
            density += term[0] * gmodel_spheroid_function(
                    m / term[1], false, a);
    }
    return density;
}

// The point of the frame of a spheroid at (x, y, z) of the grid g (in
// voxels; see transform_cpos_posa_incl), at the given posa and incl
// (radians)
template<typename T> constexpr void
gmodel_spheroid_point(
        T x, T y, T z, T posa, T incl,
        const SpheroidArgs<T>& a, const GridArgs<T>& g,
        T& xn, T& yn, T& zn)
{
    gmodel_voxel_to_sky(x, y, z, g, xn, yn, zn);
    transform_cpos_posa_incl(xn, yn, zn, a.xpos[0], a.ypos[0], posa, incl);
}

// The point of the projection of a spheroid at (x, y) of the grid g (in
// pixels), along its major and minor axes, at the given posa (radians):
// that of its frame (see gmodel_spheroid_point) before its inclination
template<typename T> constexpr void
gmodel_spheroid_sky_point(
        T x, T y, T posa,
        const SpheroidArgs<T>& a, const GridArgs<T>& g, T& xn, T& yn)
{
    gmodel_pixel_to_sky(x, y, g, xn, yn);
    transform_cpos(xn, yn, a.xpos[0], a.ypos[0]);
    transform_posa(xn, yn, posa);
}

// The value of the plane p of the Jeans tables of a spheroid at the point
// (i + tr, j + tz) of them (see SpheroidArgs::jeans), bilinear
template<typename T> constexpr T
gmodel_spheroid_jeans_value(
        const SpheroidArgs<T>& a, int p, int i, int j, T tr, T tz)
{
    const T* plane = a.jeans + p * a.jeans_nr * a.jeans_nz;
    const T* row0 = plane + i * a.jeans_nz;
    const T* row1 = row0 + a.jeans_nz;
    return (1 - tr) * ((1 - tz) * row0[j] + tz * row0[j + 1])
            + tr * ((1 - tz) * row1[j] + tz * row1[j + 1]);
}

// The mean velocity and the dispersion on the line of sight of the stars
// of a spheroid at the point of its frame at the distance R from its
// axis, the azimuth theta and the height z, seen at the inclination incl
// (radians), of its Jeans tables (see SpheroidArgs::jeans: of cylinders,
// on ln R and ln |z|, or of spheres, on ln r and the polar angle), and
// the mean velocity as a vector of its frame, if wanted (vector): its
// rotation
template<typename T> constexpr void
gmodel_spheroid_jeans_kinematics(
        T R, T theta, T z, T incl, const SpheroidArgs<T>& a,
        T& velocity, T& dispersion, T* vector)
{
    // (the position in the tables, in points, at their nearest point
    // beyond them: e.g. at the centre, R = 0)
    const T* range = a.jeans_range;
    T u, v;
    if (a.jeans_spherical)
    {
        u = std::log(std::sqrt(R * R + z * z));
        v = std::atan2(R, std::abs(z));
    }
    else
    {
        u = std::log(R);
        v = std::log(std::abs(z));
    }
    const T pr = std::min(std::max(
            (u - range[0]) / range[1], T{0}), T(a.jeans_nr - 1));
    const T pz = std::min(std::max(
            (v - range[2]) / range[3], T{0}), T(a.jeans_nz - 1));
    if (std::isnan(pr) || std::isnan(pz))
    {
        velocity = dispersion = T(NAN);
        if (vector)
            vector[0] = vector[1] = vector[2] = T(NAN);
        return;
    }
    const int i = std::min(int(pr), a.jeans_nr - 2);
    const int j = std::min(int(pz), a.jeans_nz - 2);
    const T tr = pr - i;
    const T tz = pz - j;
    const T vphi = gmodel_spheroid_jeans_value(a, 0, i, j, tr, tz);
    const T srad = gmodel_spheroid_jeans_value(a, 1, i, j, tr, tz);
    const T stan = gmodel_spheroid_jeans_value(a, 2, i, j, tr, tz);
    const T sver = gmodel_spheroid_jeans_value(a, 3, i, j, tr, tz);
    velocity = a.vsys[0] + vphi * std::cos(theta) * std::sin(incl);
    if (a.jeans_spherical)
    {
        // (the polar angle from the axis; at the centre, as at the
        // midplane)
        const T r = std::sqrt(R * R + z * z);
        const T sin_p = r > 0 ? R / r : T{1};
        const T cos_p = r > 0 ? z / r : T{0};
        dispersion = gmodel_spherical_ellipsoid_dispersion(
                srad, stan, sver, theta, sin_p, cos_p, incl);
    }
    else
    {
        dispersion = gmodel_ellipsoid_dispersion(
                srad, stan, sver, theta, incl);
    }
    if (vector)
    {
        vector[0] = -vphi * std::sin(theta);
        vector[1] = vphi * std::cos(theta);
        vector[2] = 0;
    }
}

// The mean velocity and the dispersion on the line of sight of the stars
// of a spheroid at the point (x, y, z) of its frame, at the distance R
// from its axis and the azimuth theta, seen at the inclination incl
// (radians), of its traits (see SpheroidArgs::vpt; beyond its nodes,
// those of its last node, see nodewise): its velocity traits of R and
// theta, times their height traits of |z| (cylinders), and its dispersion
// traits of the spherical radius r and theta, on spheres, with their
// velocity ellipsoid aligned with them; and the mean velocity as a vector
// of its frame, if wanted (vector). Turned: whether it has theta0 (see
// gmodel_smspheroid_evaluate_voxel).
template<bool Turned, typename T> constexpr void
gmodel_spheroid_traits_kinematics(
        T x, T y, T z, T R, T theta, T incl, const SpheroidArgs<T>& a,
        T& velocity, T& dispersion, T* vector)
{
    const int rnidx = ring_index(R, a.nrnodes, a.rnodes);
    // The position and the azimuth that the traits take (see DiskPoint)
    T xt = x, yt = y, thetat = theta;
    if constexpr (Turned) {
        transform_theta0(xt, yt, a.theta0[0] * DEG_TO_RAD<T>);
        thetat = std::atan2(yt, xt);
    }
    if (vector) {
        gmodel_disk_velocity(
                vector, a.vpt, a.vht, a.vpt_directions, rnidx, a.rnodes,
                a.nrnodes, xt, yt, R, thetat, z, z, incl);
        if constexpr (Turned)
            transform_theta0_inverse(
                    vector[0], vector[1], a.theta0[0] * DEG_TO_RAD<T>);
    }

    // Velocity traits: their speeds, projected on the line of sight, and
    // the systemic velocity
    velocity = a.vsys[0] + gmodel_traits_sum<vp_trait<T>, vh_trait<T>>(
            a.vpt, a.vht, rnidx, a.rnodes, a.nrnodes,
            xt, yt, R, thetat, z,
            [&](int i, T value) {
                return vp_disk_project(
                        value, a.vpt_directions[i], R, theta, z, incl);
            });

    // Dispersion traits, on spheres (of the radius r at the azimuth theta,
    // their height traits those of the factor one, at the midplane): the
    // sum of those along each direction (DPT_DIRECTION_*: along r, theta
    // and the polar angle, which are those of the cylinder at the
    // midplane), positive, and the velocity ellipsoid of the sums on the
    // line of sight
    const T r = std::sqrt(R * R + z * z);
    const int rsidx = ring_index(r, a.nrnodes, a.rnodes);
    T sums[4] = {0, 0, 0, 0};
    gmodel_traits_each<dp_trait<T>, dh_trait<T>>(
            [&](int i, T value) {
                sums[a.dpt_directions ? a.dpt_directions[i]
                                      : DPT_DIRECTION_ISO] += value;
            },
            a.dpt, a.dht, rsidx, a.rnodes, a.nrnodes,
            r * std::cos(thetat), r * std::sin(thetat), r, thetat, T{0},
            Unprojected{});
    const T iso = sums[DPT_DIRECTION_ISO];
    // (the polar angle from the axis; at the centre, as at the midplane)
    const T sin_p = r > 0 ? R / r : T{1};
    const T cos_p = r > 0 ? z / r : T{0};
    dispersion = a.dpt_directions
            ? gmodel_spherical_ellipsoid_dispersion(
                    std::abs(iso + sums[DPT_DIRECTION_RAD]),
                    std::abs(iso + sums[DPT_DIRECTION_TAN]),
                    std::abs(iso + sums[DPT_DIRECTION_VER]), theta, sin_p,
                    cos_p, incl)
            : std::abs(iso);
}

// The mean velocity and the dispersion on the line of sight of the stars
// of a spheroid at the point (x, y, z) of its frame, seen at the
// inclination incl (radians), of its kinematics (see
// gmodel_spheroid_moves), and the mean velocity as a vector of its frame,
// if wanted (vector)
template<bool Turned, typename T> constexpr void
gmodel_spheroid_kinematics(
        T x, T y, T z, T incl, const SpheroidArgs<T>& a,
        T& velocity, T& dispersion, T* vector)
{
    const T R = std::sqrt(x * x + y * y);
    const T theta = std::atan2(y, x);
    if (a.jeans)
        gmodel_spheroid_jeans_kinematics(
                R, theta, z, incl, a, velocity, dispersion, vector);
    else
        gmodel_spheroid_traits_kinematics<Turned>(
                x, y, z, R, theta, incl, a, velocity, dispersion, vector);
}

// Write the light of a point of a spheroid (rvalue; with opacity, orvalue
// after it), of the given velocity (also as a vector of the grid, vvec)
// and dispersion, at (x, y, z) of the grid g: to light, for its pixel of
// the image or its spectrum of the spectral cube (see LightAdd), and to
// its maps, and its fields (see Output).
template<Output Out, typename T, typename LightT>
constexpr void
gmodel_spheroid_light_write(
        int x, int y, int z, T rvalue, T orvalue, T vvalue, const T* vvec,
        T dvalue, const VoxelOpacity<T>* opacity,
        const GridArgs<T>& g, const FieldsArgs<T>& f, const LightT& light)
{
    light(x, y, rvalue, orvalue, vvalue, dvalue, opacity, g);
    const int idx = index_3d_to_1d(x, y, z, g.spat_size[0], g.spat_size[1]);
    gmodel_maps_write(idx, rvalue, orvalue, vvalue, vvec, dvalue, g);
    if constexpr (Out == Output::Fields)
        gmodel_volume_fields_write(idx, rvalue, vvalue, dvalue, g, f);
}

// Evaluate the voxel (x, y, z) of a smooth spheroid: its density (see
// SPHEROID_SUBGRID) times the depth of the voxel is its light, with its
// kinematics, if any (see gmodel_spheroid_moves; in the voxels near the
// centre, the mean velocity and the dispersion of the velocities of the
// points of their mean density). light takes the light of the voxel for
// the pixel and the spectrum of its spaxel (see LightAdd), which the
// other voxels of the spaxel add to too: one thread adds them in turn, or
// a warp keeps them to add up in order. Only this voxel writes to its
// other outputs. Out is what it writes (see Output; its line opacity, if
// a.opt has traits, of the spherical radius and the azimuth, on spheres,
// as its dispersion traits; at the centre of the voxel), and Turned
// whether it has theta0 (see SpheroidArgs), whose code only the kernels of
// turned spheroids have.
template<Output Out, bool Turned, typename T, typename LightT>
constexpr void
gmodel_smspheroid_evaluate_voxel(
        int x, int y, int z, const SpheroidArgs<T>& a, const GridArgs<T>& g,
        const FieldsArgs<T>& f, const LightT& light)
{
    const T posa = a.posa[0] * DEG_TO_RAD<T>;
    const T incl = a.incl[0] * DEG_TO_RAD<T>;
    T xn, yn, zn;
    gmodel_spheroid_point<T>(x, y, z, posa, incl, a, g, xn, yn, zn);

    // The density: the mean over the voxel near the centre, or that at
    // the centre of the voxel
    const T diagonal = std::sqrt(
            g.spat_step[0] * g.spat_step[0]
            + g.spat_step[1] * g.spat_step[1]
            + g.spat_step[2] * g.spat_step[2]);
    const T rn = std::sqrt(xn * xn + yn * yn + zn * zn);
    const bool moves = gmodel_spheroid_moves(a);
    T rvalue = 0;
    T vvalue = 0;
    T dvalue = 0;
    // (the velocity as a vector, if wanted)
    T vvec[3] = {0, 0, 0};
    T* const vector = g.vvec_cmp ? vvec : nullptr;
    if (rn < SPHEROID_CENTRE_VOXELS<T> * diagonal)
    {
        // (and the first two moments of the velocities of the sub-points,
        // weighted by their density, about vsys: in float32, about 0 the
        // square of a vsys of thousands of km/s cancels the dispersion)
        const T vref = a.vsys[0];
        T sum_v = 0;
        T sum_v2 = 0;
        T sum_vec[3] = {0, 0, 0};
        constexpr int n = SPHEROID_SUBGRID;
        for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
        for (int k = 0; k < n; ++k)
        {
            T xs, ys, zs;
            gmodel_spheroid_point<T>(
                    x + (i + T{0.5}) / n - T{0.5},
                    y + (j + T{0.5}) / n - T{0.5},
                    z + (k + T{0.5}) / n - T{0.5},
                    posa, incl, a, g, xs, ys, zs);
            const T density = gmodel_spheroid_density(
                    xs, ys, zs, a);
            rvalue += density;
            if (moves && density)
            {
                T v, s, vs[3];
                gmodel_spheroid_kinematics<Turned>(
                        xs, ys, zs, incl, a, v, s, vector ? vs : nullptr);
                const T dv = v - vref;
                sum_v += density * dv;
                sum_v2 += density * (dv * dv + s * s);
                if (vector)
                    for (int c = 0; c < 3; ++c)
                        sum_vec[c] += density * vs[c];
            }
        }
        if (moves && rvalue)
        {
            const T mean = sum_v / rvalue;
            vvalue = vref + mean;
            dvalue = std::sqrt(std::max(sum_v2 / rvalue - mean * mean,
                                        T{0}));
            if (vector)
                for (int c = 0; c < 3; ++c)
                    vvec[c] = sum_vec[c] / rvalue;
        }
        rvalue /= n * n * n;
    }
    else
    {
        rvalue = gmodel_spheroid_density(xn, yn, zn, a);
        if (moves && rvalue)
            gmodel_spheroid_kinematics<Turned>(
                    xn, yn, zn, incl, a, vvalue, dvalue, vector);
    }
    if (!rvalue)
        return;
    if (vector && moves)
        gmodel_vector_to_grid(vvec, posa, incl, g);
    rvalue *= g.spat_step[2];

    // The opacity in front of the light, and the light that it lets
    // through (that of the image)
    constexpr bool dimmed = Out == Output::Dimmed;
    VoxelOpacity<T> opacity;
    if (dimmed)
        opacity = gmodel_voxel_opacity(x, y, z, g);
    const T orvalue = dimmed
            ? rvalue * gmodel_attenuation(
                    opacity, g.nopacity, g.opacity_ratios)
            : rvalue;
    gmodel_spheroid_light_write<Out>(
            x, y, z, rvalue, orvalue, vvalue, vvec, dvalue,
            dimmed ? &opacity : nullptr, g, f, light);
    if (Out == Output::Fields && a.opt.uids) {
        if constexpr (Turned)
            transform_theta0(xn, yn, a.theta0[0] * DEG_TO_RAD<T>);
        const T theta = std::atan2(yn, xn);
        gmodel_line_opacity_fields_write(
                index_3d_to_1d(x, y, z, g.spat_size[0], g.spat_size[1]),
                rvalue, ring_index(rn, a.nrnodes, a.rnodes),
                rn * std::cos(theta), rn * std::sin(theta), rn, theta, a, g,
                f);
    }
}

// Evaluate the pixel (x, y) of the projection of a smooth spheroid, on a
// grid without a depth axis: its surface density (see SPHEROID_SUBGRID) is
// its light, of its pieces or its function (see
// gmodel_spheroid_surface_density), given to light (see LightAdd). Only
// this pixel writes to its outputs.
template<typename T, typename LightT>
constexpr void
gmodel_smspheroid_evaluate_pixel(
        int x, int y, const SpheroidArgs<T>& a, const GridArgs<T>& g,
        const LightT& light)
{
    const T posa = a.posa[0] * DEG_TO_RAD<T>;
    T xn, yn;
    gmodel_spheroid_sky_point<T>(x, y, posa, a, g, xn, yn);

    // The surface density: the mean over the pixel near the centre, or
    // that at the centre of the pixel
    const T diagonal = std::sqrt(
            g.spat_step[0] * g.spat_step[0]
            + g.spat_step[1] * g.spat_step[1]);
    T rvalue = 0;
    if (std::sqrt(xn * xn + yn * yn) < SPHEROID_CENTRE_VOXELS<T> * diagonal)
    {
        constexpr int n = SPHEROID_SUBGRID;
        for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
        {
            T xs, ys;
            gmodel_spheroid_sky_point<T>(
                    x + (i + T{0.5}) / n - T{0.5},
                    y + (j + T{0.5}) / n - T{0.5},
                    posa, a, g, xs, ys);
            rvalue += gmodel_spheroid_surface_density(xs, ys, a);
        }
        rvalue /= n * n;
    }
    else
    {
        rvalue = gmodel_spheroid_surface_density(xn, yn, a);
    }
    if (!rvalue)
        return;
    // (a spheroid without kinematics, seen without depth: no velocity)
    const T vvec[3] = {0, 0, 0};
    gmodel_spheroid_light_write<Output::Light, T>(
            x, y, 0, rvalue, rvalue, T{0}, vvec, T{0}, nullptr, g,
            FieldsArgs<T>{}, light);
}

} // namespace gbkfit
