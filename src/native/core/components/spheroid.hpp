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

// The density of a spheroid at the point (x, y, z) of its frame (see
// SpheroidArgs)
template<typename T> constexpr T
gmodel_spheroid_density(T x, T y, T z, const SpheroidArgs<T>& a)
{
    // (every term is within the sphere of radius rmax)
    const T R2 = x * x + y * y;
    const T rmax = a.profile.rmax;
    if (R2 + z * z > rmax * rmax)
        return 0;
    return gmodel_profile_density(R2, z, T{1}, a.profile);
}

// The point of the frame of a spheroid at the voxel (x, y, z) of the grid
// g (see transform_cpos_posa_incl), at the given posa and incl (radians)
template<typename T> constexpr void
gmodel_spheroid_point(
        int x, int y, int z, T posa, T incl,
        const SpheroidArgs<T>& a, const GridArgs<T>& g,
        T& xn, T& yn, T& zn)
{
    gmodel_voxel_to_sky(x, y, z, g, xn, yn, zn);
    transform_cpos_posa_incl(xn, yn, zn, a.xpos[0], a.ypos[0], posa, incl);
}

// The point of the projection of a spheroid at the pixel (x, y) of the
// grid g, along its major and minor axes, at the given posa (radians):
// that of its frame (see gmodel_spheroid_point) before its inclination
template<typename T> constexpr void
gmodel_spheroid_sky_point(
        int x, int y, T posa,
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

// Evaluate the voxel (x, y, z) of a smooth spheroid: its density at the
// point of the voxel times the depth of the voxel is its light, with its
// kinematics there, if any (see gmodel_spheroid_moves). light takes the
// light of the voxel for the pixel and the spectrum of its spaxel (see
// LightAdd), which the other voxels of the spaxel add to too: one thread
// adds them in turn, or a warp keeps them to add up in order. Only this
// voxel writes to its other outputs. Out is what it writes (see Output;
// its line opacity, if a.opt has traits, of the spherical radius and the
// azimuth, on spheres, as its dispersion traits), and Turned whether it
// has theta0 (see SpheroidArgs), whose code only the kernels of turned
// spheroids have.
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

    T vvalue = 0;
    T dvalue = 0;
    // (the velocity as a vector, if wanted)
    T vvec[3] = {0, 0, 0};
    T* const vector = g.vvec_cmp ? vvec : nullptr;
    const bool moves = gmodel_spheroid_moves(a);
    T rvalue = gmodel_spheroid_density(xn, yn, zn, a);
    if (moves && rvalue)
        gmodel_spheroid_kinematics<Turned>(
                xn, yn, zn, incl, a, vvalue, dvalue, vector);
    if (!rvalue)
        return;
    if (vector && moves)
        gmodel_vector_to_grid(vvec, posa, incl, g);
    rvalue *= gmodel_plane_length(z, g);

    gmodel_volume_write<Out>(
            x, y, z, rvalue, vvalue, vvec, dvalue, g, f, light);
    if (Out == Output::Fields && a.opt.uids) {
        if constexpr (Turned)
            transform_theta0(xn, yn, a.theta0[0] * DEG_TO_RAD<T>);
        const T rn = std::sqrt(xn * xn + yn * yn + zn * zn);
        const T theta = std::atan2(yn, xn);
        gmodel_line_opacity_fields_write(
                index_3d_to_1d(x, y, z, g.spat_size[0], g.spat_size[1]),
                rvalue, ring_index(rn, a.nrnodes, a.rnodes),
                rn * std::cos(theta), rn * std::sin(theta), rn, theta, a, g,
                f);
    }
}

// Evaluate the pixel (x, y) of the projection of a smooth spheroid, on a
// grid without a depth axis: its surface density at the point of the pixel
// is its light (see gmodel_profile_surface_density), given to light (see
// LightAdd). Only this pixel writes to its outputs.
template<typename T, typename LightT>
constexpr void
gmodel_smspheroid_evaluate_pixel(
        int x, int y, const SpheroidArgs<T>& a, const GridArgs<T>& g,
        const LightT& light)
{
    const T posa = a.posa[0] * DEG_TO_RAD<T>;
    T xn, yn;
    gmodel_spheroid_sky_point<T>(x, y, posa, a, g, xn, yn);

    const T rvalue = gmodel_profile_surface_density(xn, yn, a.profile);
    if (!rvalue)
        return;
    // (a spheroid without kinematics, seen without depth: no velocity)
    const T vvec[3] = {0, 0, 0};
    gmodel_volume_write<Output::Light>(
            x, y, 0, rvalue, T{0}, vvec, T{0}, g, FieldsArgs<T>{}, light);
}

} // namespace gbkfit
