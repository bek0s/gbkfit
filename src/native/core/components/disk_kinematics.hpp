#pragma once

// The velocity and the dispersion of a component

#include <algorithm>
#include <cmath>

#include "core/components/cone_args.hpp"
#include "core/components/disk_args.hpp"
#include "core/components/grid_args.hpp"
#include "core/components/trait_sums.hpp"
#include "core/constants.hpp"
#include "core/sky.hpp"
#include "core/traits/factors.hpp"
#include "core/traits/nodes.hpp"
#include "core/traits/uids.hpp"
#include "core/traits/velocity.hpp"

namespace gbkfit {

// The project of gmodel_traits_sum of the traits that are not projected:
// their values as they are
struct Unprojected
{
    template<typename T> constexpr T
    operator()(int, T value) const
    {
        return value;
    }
};

// The speed v of the tangential velocity traits of a disk at the radius r
// in the ring rnidx, corrected for its pressure support vpress at its
// nodes (see DiskArgs::vpress): sign(v) sqrt(max(0, v^2 + vpress)), the
// speed of a fluid whose circular velocity is v
template<typename T> constexpr T
gmodel_disk_tangential(T v, int rnidx, const T* rnodes, const T* vpress, T r)
{
    const T v2 = v * v + nodewise(r, rnidx, rnodes, vpress);
    return std::copysign(std::sqrt(std::max(v2, T(0))), v);
}

// The velocity of the velocity traits of a disk at the point (x, y) of
// its frame, as a vector of its frame, but for its planar traits along x,
// with a pressure support vpress: that of gmodel_disk_velocity, its
// tangential traits as one, corrected for it (see gmodel_disk_tangential)
template<typename T> constexpr void
gmodel_disk_velocity_pressure(
        T* out, const TraitSet<T>& pt, const TraitSet<T>& ht,
        const int* directions, int rnidx, const T* rnodes, int nrnodes,
        T x, T y, T r, T theta, T h, T z, T incl, const T* vpress)
{
    T vtan = 0;
    gmodel_traits_each<vp_trait<T>, vh_trait<T>>(
            [&](int i, T value) {
                if (directions[i] == VPT_DIRECTION_PLANE)
                    out[1] += value;
                else if (directions[i] == VPT_DIRECTION_TAN)
                    vtan += value;
                else
                    vp_disk_vector(
                            out, value, directions[i], r, theta, z, incl);
            },
            pt, ht, rnidx, rnodes, nrnodes, x, y, r, theta, h,
            Unprojected{});
    vp_disk_vector(
            out, gmodel_disk_tangential(vtan, rnidx, rnodes, vpress, r),
            VPT_DIRECTION_TAN, r, theta, z, incl);
}

// The velocity of the velocity traits of a disk (or of a spheroid) at the
// point (x, y) of its frame, at the radius r and the azimuth theta, with
// its height traits at the height h, as a vector of its frame (see
// vp_disk_vector, with the height z): the speeds of the traits along their
// directions (of directions), and of planar ones in its plane (see
// vp_trait_plane_x); with a pressure support (vpress, of a disk), the
// tangential ones as one, corrected for it (see
// gmodel_disk_velocity_pressure)
template<typename T> constexpr void
gmodel_disk_velocity(
        T* out, const TraitSet<T>& pt, const TraitSet<T>& ht,
        const int* directions, int rnidx, const T* rnodes, int nrnodes,
        T x, T y, T r, T theta, T h, T z, T incl,
        const T* vpress = nullptr)
{
    out[0] = out[1] = out[2] = 0;
    if (vpress) {
        gmodel_disk_velocity_pressure(
                out, pt, ht, directions, rnidx, rnodes, nrnodes,
                x, y, r, theta, h, z, incl, vpress);
    } else {
        gmodel_traits_each<vp_trait<T>, vh_trait<T>>(
                [&](int i, T value) {
                    if (directions[i] == VPT_DIRECTION_PLANE)
                        out[1] += value;
                    else
                        vp_disk_vector(
                                out, value, directions[i], r, theta, z,
                                incl);
                },
                pt, ht, rnidx, rnodes, nrnodes, x, y, r, theta, h,
                Unprojected{});
    }
    gmodel_traits_each<vp_trait_plane_x<T>, vh_trait<T>>(
            [&](int i, T value) {
                if (directions[i] == VPT_DIRECTION_PLANE)
                    out[0] += value;
            },
            pt, ht, rnidx, rnodes, nrnodes, x, y, r, theta, h,
            Unprojected{});
}

// The azimuth of the line of nodes of a disk with theta0 (radians), at the
// radius r of the ring rnidx (see DiskArgs::theta0)
template<typename T> constexpr T
gmodel_disk_theta0(const DiskArgs<T>& a, int rnidx, T r)
{
    return (a.tilted ? nodewise(r, rnidx, a.rnodes, a.theta0) : a.theta0[0])
            * DEG_TO_RAD<T>;
}

// The velocity of the velocity traits of a disk at a point of its traits
// (see DiskPoint), as a vector of the frame of its ring (see
// gmodel_disk_velocity). With theta0 (see DiskArgs), the vector is made
// along the axes of the patterns, and turned to those of the frame.
template<bool RareTerms, typename T> constexpr void
gmodel_disk_frame_velocity(
        T* out, const DiskArgs<T>& a, int rnidx,
        T x, T y, T r, T theta, T h, T z, T incl)
{
    if constexpr (RareTerms) {
        // (the line of sight of the parameters)
        if (a.incl0)
            incl = (a.tilted ? nodewise(r, rnidx, a.rnodes, a.incl0)
                             : a.incl0[0]) * DEG_TO_RAD<T>;
    }
    gmodel_disk_velocity(
            out, a.vpt, a.vht, a.vpt_directions, rnidx, a.rnodes, a.nrnodes,
            x, y, r, theta, h, z, incl, RareTerms ? a.vpress : nullptr);
    if constexpr (RareTerms) {
        if (a.theta0)
            transform_theta0_inverse(
                    out[0], out[1], gmodel_disk_theta0(a, rnidx, r));
    }
}

// The speed on the line of sight of the velocity traits of a disk at the
// point (x, y) of its frame, with a pressure support: that of
// gmodel_disk_los_velocity, its tangential traits as one, corrected for
// it (see gmodel_disk_tangential)
template<typename T> constexpr T
gmodel_disk_los_velocity_pressure(
        const DiskArgs<T>& a, int rnidx,
        T x, T y, T r, T theta, T h, T z, T incl)
{
    T sum = 0;
    T vtan = 0;
    gmodel_traits_each<vp_trait<T>, vh_trait<T>>(
            [&](int i, T value) {
                if (a.vpt_directions[i] == VPT_DIRECTION_TAN)
                    vtan += value;
                else
                    sum += vp_disk_project(
                            value, a.vpt_directions[i], r, theta, z, incl);
            },
            a.vpt, a.vht, rnidx, a.rnodes, a.nrnodes, x, y, r, theta, h,
            Unprojected{});
    return sum + vp_disk_project(
            gmodel_disk_tangential(vtan, rnidx, a.rnodes, a.vpress, r),
            VPT_DIRECTION_TAN, r, theta, z, incl);
}

// The speed on the line of sight of the velocity traits of a disk at the
// point (x, y) of its frame, at the radius r and the azimuth theta, with
// its height traits at the height h, seen at the inclination incl
// (radians), each projected by its direction at the height z (see
// vp_disk_project). In the kernels of the rare terms (see
// gmodel_disk_rare_terms), with a pressure support, the tangential ones as
// one, corrected for it (see gmodel_disk_los_velocity_pressure), and of a
// disk with theta0, whose point is that of the traits, see
// gmodel_disk_frame_velocity
template<bool RareTerms, typename T> constexpr T
gmodel_disk_los_velocity(
        const DiskArgs<T>& a, int rnidx,
        T x, T y, T r, T theta, T h, T z, T incl)
{
    if constexpr (RareTerms) {
        if (a.theta0) {
            T v[3];
            gmodel_disk_frame_velocity<true>(
                    v, a, rnidx, x, y, r, theta, h, z, incl);
            return v[1] * std::sin(incl) + v[2] * std::cos(incl);
        }
        if (a.vpress)
            return gmodel_disk_los_velocity_pressure(
                    a, rnidx, x, y, r, theta, h, z, incl);
    }
    return gmodel_traits_sum<vp_trait<T>, vh_trait<T>>(
            a.vpt, a.vht, rnidx, a.rnodes, a.nrnodes, x, y, r, theta, h,
            [&](int i, T value) {
                return vp_disk_project(
                        value, a.vpt_directions[i], r, theta, z, incl);
            });
}

// The velocity of the velocity traits of a cone at the point (x, y, z) of
// its frame (see ConeArgs), at the distance r from its apex and the
// azimuth theta, with its height traits at the distance d from the
// mid-surface of its walls, as a vector of its frame (see vp_cone_vector)
template<typename T> constexpr void
gmodel_cone_velocity(
        T* out, const ConeArgs<T>& a, int rnidx,
        T x, T y, T z, T r, T theta, T d)
{
    out[0] = out[1] = out[2] = 0;
    gmodel_traits_each<vp_trait<T>, vh_trait<T>>(
            [&](int i, T value) {
                vp_cone_vector(out, value, a.vpt_directions[i], x, y, z, r);
            },
            a.vpt, a.vht, rnidx, a.rnodes, a.nrnodes, x, y, r, theta, d,
            Unprojected{});
}

// The velocity dispersion on the line of sight of a velocity ellipsoid of
// the dispersions srad, stan and sver along the radial, tangential and
// vertical directions of the cylinder of an axisymmetric component, at the
// azimuth theta, seen at the inclination incl (radians): sqrt(stan^2
// cos^2(theta) sin^2(incl) + srad^2 sin^2(theta) sin^2(incl) + sver^2
// cos^2(incl))
template<typename T> constexpr T
gmodel_ellipsoid_dispersion(T srad, T stan, T sver, T theta, T incl)
{
    const T sin_incl = std::sin(incl);
    const T rad = srad * std::sin(theta) * sin_incl;
    const T tan = stan * std::cos(theta) * sin_incl;
    const T ver = sver * std::cos(incl);
    return std::sqrt(rad * rad + tan * tan + ver * ver);
}

// The velocity dispersion on the line of sight of a velocity ellipsoid
// aligned with spheres, of the dispersions srad, stan and spol along the
// spherical radius, the azimuth and the polar angle of a spheroid, at the
// azimuth theta and the polar angle of sine sin_p and cosine cos_p (from
// its axis), seen at the inclination incl (radians): the line of sight is
// (0, sin(incl), cos(incl)) in its frame, so that it is sin_p sin(theta)
// sin(incl) + cos_p cos(incl) along the radius, cos(theta) sin(incl)
// along the azimuth and cos_p sin(theta) sin(incl) - sin_p cos(incl)
// along the polar angle (on the midplane, sin_p = 1, those of the
// cylinder, see gmodel_ellipsoid_dispersion)
template<typename T> constexpr T
gmodel_spherical_ellipsoid_dispersion(
        T srad, T stan, T spol, T theta, T sin_p, T cos_p, T incl)
{
    const T sin_incl = std::sin(incl);
    const T cos_incl = std::cos(incl);
    const T sin_theta = std::sin(theta);
    const T rad = srad * (sin_p * sin_theta * sin_incl + cos_p * cos_incl);
    const T tan = stan * std::cos(theta) * sin_incl;
    const T pol = spol * (cos_p * sin_theta * sin_incl - sin_p * cos_incl);
    return std::sqrt(rad * rad + tan * tan + pol * pol);
}

// Whether a disk takes the kernels of the rare terms (their template
// parameter RareTerms), which alone have their code, so that the other
// kernels have none of its registers and local memory (on a GPU): its
// dispersion is anisotropic (its dispersion traits have directions, or the
// dispersion of its equilibrium is along z only, see
// gmodel_disk_dispersion), its pressure support corrects its tangential
// traits (see gmodel_disk_los_velocity), or it is seen from another side
// (see DiskArgs::theta0)
template<typename T> constexpr bool
gmodel_disk_rare_terms(const DiskArgs<T>& a)
{
    return a.dpt_directions || a.deq_vertical || a.vpress || a.theta0;
}

// The velocity dispersion of a disk on the line of sight at the point
// (x, y, r, theta) of its plane, in the ring rnidx, at the height h above
// it, seen at the inclination incl (radians): its dispersion traits (each
// polar trait times its height trait), positive, with the dispersion of
// its vertical equilibrium in quadrature. Isotropic, the absolute value of
// the sum of the traits. In the kernels of the rare terms (see
// gmodel_disk_rare_terms), the velocity ellipsoid (of an isotropic
// dispersion, the same): the dispersion along each direction (radial,
// tangential, vertical) is the absolute value of the sum of the isotropic
// traits and those along it, with the equilibrium along every direction
// or along z only (deq_vertical), and that on the line of sight is
// sqrt(s_tan^2 cos^2(theta) sin^2(incl) + s_rad^2 sin^2(theta) sin^2(incl)
// + s_ver^2 cos^2(incl)).
template<bool RareTerms, typename T> constexpr T
gmodel_disk_dispersion(
        const DiskArgs<T>& a, int rnidx, T x, T y, T r, T theta, T h, T incl)
{
    // Ensure positive dispersion
    // Ideally, we want the caller to never use parameter values that result in
    // a negative dispersion. Unfortunately, this is hard to achieve.
    // Forcing a positive dispersion is a reasonable solution.
    if constexpr (!RareTerms)
    {
        const T dvalue = std::abs(gmodel_traits_sum<dp_trait<T>, dh_trait<T>>(
                a.dpt, a.dht, rnidx, a.rnodes, a.nrnodes,
                x, y, r, theta, h, Unprojected{}));
        return a.deq ? std::hypot(dvalue, nodewise(r, rnidx, a.rnodes, a.deq))
                     : dvalue;
    }
    else
    {
        // The sum of the traits along each direction (DPT_DIRECTION_*)
        T sums[4] = {0, 0, 0, 0};
        gmodel_traits_each<dp_trait<T>, dh_trait<T>>(
                [&](int i, T value) {
                    sums[a.dpt_directions ? a.dpt_directions[i]
                                          : DPT_DIRECTION_ISO] += value;
                },
                a.dpt, a.dht, rnidx, a.rnodes, a.nrnodes,
                x, y, r, theta, h, Unprojected{});
        const T iso = sums[DPT_DIRECTION_ISO];
        T srad = std::abs(iso + sums[DPT_DIRECTION_RAD]);
        T stan = std::abs(iso + sums[DPT_DIRECTION_TAN]);
        T sver = std::abs(iso + sums[DPT_DIRECTION_VER]);
        if (a.deq)
        {
            const T deq = nodewise(r, rnidx, a.rnodes, a.deq);
            sver = std::hypot(sver, deq);
            if (!a.deq_vertical) {
                srad = std::hypot(srad, deq);
                stan = std::hypot(stan, deq);
            }
        }

        // The velocity ellipsoid on the line of sight
        if (a.theta0)
            theta -= gmodel_disk_theta0(a, rnidx, r);
        return gmodel_ellipsoid_dispersion(srad, stan, sver, theta, incl);
    }
}

} // namespace gbkfit
