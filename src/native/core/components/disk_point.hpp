#pragma once

// A point of a smooth disk, and the area or volume of the sky it covers

#include <cmath>

#include "core/components/disk_args.hpp"
#include "core/components/disk_kinematics.hpp"
#include "core/components/grid_args.hpp"
#include "core/components/rings.hpp"
#include "core/constants.hpp"
#include "core/sky.hpp"
#include "core/traits/distortion.hpp"
#include "core/traits/nodes.hpp"

namespace gbkfit {

// Whether a smooth disk takes the kernels of the search of its rings
// (their template parameter RingSearch), which alone have its code (see
// ring_crossing), so that the kernels of the other disks have none of its
// registers (on a GPU, they would run at a lower occupancy): it is loose
// or tilted
template<typename T> constexpr bool
gmodel_disk_ring_search(const DiskArgs<T>& a)
{
    return a.loose || a.tilted;
}

// The derivatives with the radius of the position angle and the inclination
// (radians per unit of length) of a tilted disk, and of the centre of a
// loose one, at the radius rn of the ring of the node rnidx: linear in it,
// and 0 beyond the last node, where the disk keeps its geometry (see
// nodewise_slope); 0 for a disk that is not tilted or loose
template<typename T> constexpr void
gmodel_disk_geometry_slopes(
        const DiskArgs<T>& a, int rnidx, T rn,
        T& dposa, T& dincl, T& dxpos, T& dypos)
{
    dposa = dincl = dxpos = dypos = 0;
    if (a.tilted)
    {
        dposa = nodewise_slope(rn, rnidx, a.rnodes, a.posa) * DEG_TO_RAD<T>;
        dincl = nodewise_slope(rn, rnidx, a.rnodes, a.incl) * DEG_TO_RAD<T>;
    }
    if (a.loose)
    {
        dxpos = nodewise_slope(rn, rnidx, a.rnodes, a.xpos);
        dypos = nodewise_slope(rn, rnidx, a.rnodes, a.ypos);
    }
}

// The displacement of the midplane of a disk by its vertical distortion
// traits at the point (r, theta) of its plane, in the ring rnidx (see
// zp_trait), and its derivatives with r and theta, dr and dtheta (see
// zp_trait_slopes)
template<typename T> constexpr T
gmodel_disk_displacement(
        const DiskArgs<T>& a, int rnidx, T r, T theta, T& dr, T& dtheta)
{
    const T* cvalues = a.zpt.cvalues;
    const T* pvalues = a.zpt.pvalues;
    T sum = 0;
    dr = dtheta = 0;
    for (int i = 0; i < a.zpt.n; ++i)
    {
        const int uid = a.zpt.uids[i];
        T value = 0, value_dr = 0, value_dtheta = 0;
        zp_trait(
                value, uid, cvalues, pvalues, rnidx, a.rnodes, a.nrnodes,
                T(0), T(0), r, theta);
        zp_trait_slopes(
                value_dr, value_dtheta, value, uid, cvalues, pvalues,
                rnidx, a.rnodes, a.nrnodes, r, theta);
        sum += value;
        dr += value_dr;
        dtheta += value_dtheta;
        cvalues += a.zpt.ccounts[i];
        pvalues += a.zpt.pcounts[i];
    }
    return sum;
}

// A point of a disk in the frame of its ring (see gmodel_smdisk_point)
template<typename T>
struct DiskPoint
{
    // The ring: the index of its node (see ring_index) and its radius
    int rnidx = 0;
    T rn = 0;
    // The systemic velocity, the position angle and the inclination
    // (radians) of the ring
    T vsys = 0, posa = 0, incl = 0;
    // The point in the frame of the ring, whose x axis is its line of
    // nodes (see transform_cpos_posa_incl), and its height above the
    // midplane, which the vertical distortion traits displace by zeta, of
    // the derivatives zeta_dr and zeta_dtheta (see
    // gmodel_disk_displacement)
    T x = 0, y = 0, h = 0;
    T zeta = 0, zeta_dr = 0, zeta_dtheta = 0;
    // The position and the azimuth that the traits take: those in the
    // frame, but for a disk with theta0 (see DiskArgs)
    T xt = 0, yt = 0, theta = 0;
};

// Place the point p of a disk, of its position (x, y) in the frame of its
// ring and its height h above the plane of the ring: the radius and the
// ring of a disk that is not loose or tilted (RingSearch false: see
// gmodel_disk_ring_search), from the ring of p (a step or two away, see
// ring_index_near), its azimuth, and its height above the midplane, which
// the vertical distortion traits displace (of a thick disk; as the Monte
// Carlo disk places its clouds), with the slopes of the displacement in the
// frame of the ring. RareTerms: see gmodel_disk_rare_terms.
template<bool RareTerms, bool RingSearch, typename T> constexpr void
gmodel_disk_point_place(const DiskArgs<T>& a, DiskPoint<T>& p)
{
    if constexpr (!RingSearch) {
        p.rn = std::sqrt(p.x * p.x + p.y * p.y);
        p.rnidx = ring_index_near(p.rn, p.rnidx, a.nrnodes, a.rnodes);
    }
    p.xt = p.x;
    p.yt = p.y;
    if constexpr (RareTerms) {
        if (a.theta0)
            transform_theta0(
                    p.xt, p.yt, gmodel_disk_theta0(a, p.rnidx, p.rn));
    }
    p.theta = std::atan2(p.yt, p.xt);
    if (a.zpt.uids)
    {
        p.zeta = gmodel_disk_displacement(
                a, p.rnidx, p.rn, p.theta, p.zeta_dr, p.zeta_dtheta);
        p.h -= p.zeta;
        // (the patterns turn with the radius in the frame of the rings)
        if constexpr (RareTerms) {
            if (a.theta0 && a.tilted)
                p.zeta_dr += p.zeta_dtheta * DEG_TO_RAD<T>
                        * nodewise_slope(p.rn, p.rnidx, a.rnodes, a.theta0);
        }
    }
}

// The point (xn, yn, zn) of the sky of a smooth disk, in the frame of the
// ring of the node rnidx at the radius rn; the ring of a disk that is not
// loose or tilted (RingSearch false: see gmodel_disk_ring_search) follows
// from its plane (rnidx 1, or a ring near it). A thin disk has no
// heights: its point is where its plane crosses the line of sight of
// (xn, yn), and its h is zn as it is.
template<bool RareTerms, bool RingSearch, typename T>
constexpr DiskPoint<T>
gmodel_smdisk_point(
        const DiskArgs<T>& a, bool is_thin, T xn, T yn, T zn, int rnidx, T rn)
{
    DiskPoint<T> p;
    p.vsys = !a.vsys ? 0
            : a.loose ? nodewise(rn, rnidx, a.rnodes, a.vsys) : a.vsys[0];
    const T xposi = a.loose
            ? nodewise(rn, rnidx, a.rnodes, a.xpos) : a.xpos[0];
    const T yposi = a.loose
            ? nodewise(rn, rnidx, a.rnodes, a.ypos) : a.ypos[0];
    p.posa = (a.tilted ? nodewise(rn, rnidx, a.rnodes, a.posa) : a.posa[0])
            * DEG_TO_RAD<T>;
    p.incl = (a.tilted ? nodewise(rn, rnidx, a.rnodes, a.incl) : a.incl[0])
            * DEG_TO_RAD<T>;

    // world-to-disk transform
    if (is_thin) {
        transform_cpos_posa_incl(xn, yn, xposi, yposi, p.posa, p.incl);
    } else {
        transform_cpos_posa_incl(xn, yn, zn, xposi, yposi, p.posa, p.incl);
    }

    p.x = xn;
    p.y = yn;
    p.h = zn;
    p.rnidx = rnidx;
    p.rn = rn;
    gmodel_disk_point_place<RareTerms, RingSearch>(a, p);
    return p;
}

// The point p of a smooth disk that is not loose or tilted, its rings one
// plane, shift further along the line of sight (of the sky): (0, sin incl,
// cos incl) in the frame of the plane (see transform_incl), from its
// height above the plane, not its midplane
template<bool RareTerms, typename T> constexpr DiskPoint<T>
gmodel_smdisk_point_deeper(const DiskArgs<T>& a, DiskPoint<T> p, T shift)
{
    p.y += shift * std::sin(p.incl);
    p.h += p.zeta + shift * std::cos(p.incl);
    gmodel_disk_point_place<RareTerms, false>(a, p);
    return p;
}

// The Jacobian of the map of a disk from the frame of its rings to the sky
// at a point of its midplane (see gmodel_disk_jacobian), signed
template<typename T>
struct DiskJacobian
{
    T area = 0;
    T volume = 0;
};

// The Jacobian of the map of a disk from the frame of its rings, the
// radius r, the azimuth theta and the height h above its midplane, to the
// sky, at the point of its midplane under the point p (see DiskPoint):
// at the radius rn of its ring and the position (x, y) of the plane of
// the ring (at the position angle posa and the inclination incl), where
// its vertical distortions displace the midplane by zeta, of the
// derivatives dzeta_r and dzeta_theta. In the frame of the ring, where a
// step along the line of sight is n = (0, sin i, cos i) (deeper, see
// transform_incl), the derivatives of the map are
//
//   d/dr     = c' + w x (r cos theta, r sin theta, zeta)
//              + (cos theta, sin theta, dzeta_r)
//   d/dtheta = (-r sin theta, r cos theta, dzeta_theta)
//   d/dh     = (0, 0, 1)
//
// with c' the move of the centre with the radius and w = posa' n + incl'
// (1, 0, 0) the turn of the frame (see gmodel_disk_geometry_slopes). Of
// them,
//
//   volume = |d(x, y, z of the sky) / d(r, theta, h)| / r
//          = d/dr . (cos theta, sin theta, 0)
//          = 1 + c' . (cos theta, sin theta, 0)
//            + zeta (posa' sin i cos theta - incl' sin theta)
//   area   = |d(x, y of the sky) / d(r, theta)| / r
//          = (d/dr x d/dtheta) . n / r
//          = cos i volume
//            - sin i ((d/dr)_z sin theta + (d/dr)_x dzeta_theta / r)
//
// volume is the volume of the sky that a unit of volume of the disk takes
// there, and area the area of the sky that a unit of area of its midplane
// covers. By Cramer's rule, of n for (0, 0, 1), the change of the height
// per unit of depth along the line of sight is area / volume: 1, cos i
// and cos i for a flat disk. (Off the midplane, the turns change it in
// proportion to the height.)
//
// area is 0 where the rings fold on the sky (at the edge of a region where
// they overlap). A thin disk whose rings turn or move does not use it, but
// the area of the radii of its crossings, gmodel_smdisk_crossing_area.
//
// The terms of c' and w are only in the kernels of the disks whose rings
// turn or move, RingSearch (see gmodel_disk_ring_search), so that the
// kernels of the other disks have none of their registers. A disk whose
// rings stay and whose midplane is not displaced is a plane, of cos i
// and 1 everywhere.
template<bool RingSearch, typename T> constexpr DiskJacobian<T>
gmodel_disk_jacobian(const DiskArgs<T>& a, const DiskPoint<T>& p)
{
    const T rn = p.rn, zeta = p.zeta;
    const T sin_incl = std::sin(p.incl), cos_incl = std::cos(p.incl);
    DiskJacobian<T> j;
    j.area = cos_incl;
    j.volume = 1;
    if (!RingSearch && !a.zpt.uids)
        return j;
    const T rho = std::sqrt(p.x * p.x + p.y * p.y);
    const T cos_theta = rho > 0 ? p.x / rho : T(1);
    const T sin_theta = rho > 0 ? p.y / rho : T(0);
    // (d/dr of rings that stay)
    T drx = cos_theta, drz = p.zeta_dr;
    if constexpr (RingSearch)
    {
        T dposa, dincl, cx, cy, cz = 0;
        gmodel_disk_geometry_slopes(a, p.rnidx, rn, dposa, dincl, cx, cy);
        // (c', a vector, turned into the frame of the ring as its points
        // are)
        if (a.loose)
        {
            transform_posa(cx, cy, p.posa);
            transform_incl(cy, cz, p.incl);
        }
        drx += cx + dposa * (zeta * sin_incl - rn * cos_incl * sin_theta);
        drz += cz + rn * (dincl * sin_theta - dposa * sin_incl * cos_theta);
        j.volume += cx * cos_theta + cy * sin_theta
                + zeta * (dposa * sin_incl * cos_theta - dincl * sin_theta);
    }
    j.area = cos_incl * j.volume - sin_incl * (
            drz * sin_theta + (rn > 0 ? drx * p.zeta_dtheta / rn : T(0)));
    return j;
}

// The area of the sky that a unit of area of a thin loose or tilted disk
// covers at its point p (see DiskPoint), where the ring of a crossing
// passes through the point (xn, yn) of the sky, signed.
//
// It is of the radius r that ring_crossing gives, not of that of the
// exact rings (the area of gmodel_disk_jacobian): the two differ between
// two nodes, the most where the rings fold on the sky. The light over an
// area that is not of its own radii does not add up to that of the disk,
// however fine the grid.
//
// With theta the azimuth of the point in the plane of its ring, at rho
// from its centre (r, but for that difference), the area is
//
//   1 / (r |grad r x grad theta|) = cos i (rho / r) / (dr/drho)
//
// with dr/drho the derivative of r with a step in that plane away from
// the centre. The change of theta with the frame, that of the ring at r,
// is along grad r and drops out. The radius is r0 + (r1 - r0) d0 / (d0 -
// d1), of d0 and d1, the radii of the two nodes less those of the point
// in their frames.
//
// In the tail beyond the last node the disk is a plane, of cos i.
template<typename T> constexpr T
gmodel_smdisk_crossing_area(
        const DiskArgs<T>& a, T xn, T yn, const DiskPoint<T>& p)
{
    const T cos_incl = std::cos(p.incl);
    if (p.rn > a.rnodes[a.nrnodes - 1])
        return cos_incl;
    const T rho = std::sqrt(p.x * p.x + p.y * p.y);
    // The step away from the centre, on the sky
    T ux = rho > 0 ? p.x / rho : T(1);
    T uy = rho > 0 ? p.y / rho * cos_incl : T(0);
    transform_posa_inverse(ux, uy, p.posa);
    // The difference of each node, and its derivative
    T d[2], slope[2];
    for (int i = 0; i < 2; ++i)
    {
        const int k = p.rnidx - 1 + i;
        d[i] = a.rnodes[k] - rnode_radius(
                xn, yn, a.loose, a.tilted, k, a.xpos, a.ypos,
                a.posa_incl_sincos);
        slope[i] = -rnode_radius_slope(
                xn, yn, ux, uy, a.loose, a.tilted, k, a.xpos, a.ypos,
                a.posa_incl_sincos);
    }
    const T span = d[0] - d[1];
    const T dr = (a.rnodes[p.rnidx] - a.rnodes[p.rnidx - 1])
            * (d[0] * slope[1] - d[1] * slope[0]) / (span * span);
    return cos_incl * (p.rn > 0 ? rho / p.rn : T(1)) / dr;
}

// The number of evaluations of a smooth disk along each spaxel: one for
// each voxel of a thick disk, and one for a thin disk (see
// gmodel_smdisk_evaluate_spaxel)
template<typename T> constexpr int
gmodel_smdisk_size_z(const DiskArgs<T>& a, const GridArgs<T>& g)
{
    return a.rht.uids ? g.spat_size[2] : 1;
}

} // namespace gbkfit
