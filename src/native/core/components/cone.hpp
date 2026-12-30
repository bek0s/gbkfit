#pragma once

// The smooth cone

#include <cmath>

#include "core/compiler.hpp"
#include "core/components/cone_args.hpp"
#include "core/components/disk_kinematics.hpp"
#include "core/components/disk_light.hpp"
#include "core/components/grid_args.hpp"
#include "core/components/light.hpp"
#include "core/components/pieces.hpp"
#include "core/components/rings.hpp"
#include "core/components/trait_sums.hpp"
#include "core/constants.hpp"
#include "core/indices.hpp"
#include "core/sky.hpp"
#include "core/traits/factors.hpp"
#include "core/traits/velocity.hpp"

namespace gbkfit {

// A point of a smooth cone in its frame (see ConeArgs)
template<typename T>
struct ConePoint
{
    // Its shell: the index of its node (see ring_index) and its radius, the
    // distance from the apex
    int rnidx = 0;
    T rn = 0;
    // Its position, and its height, the distance from the mid-surface of
    // the walls (see SmconeVoxel::height)
    T x = 0, y = 0, z = 0, h = 0;
    // The position and the azimuth around the axis that the traits take
    // (see DiskPoint)
    T xt = 0, yt = 0, theta = 0;
};

// The evaluation of the voxel (x, y, z) of a smooth cone, one piece of the
// line of sight through it at a time (see gmodel_piece_light), with the
// kinematics at the centroid of its light.
//
// The voxel is split where the line of sight crosses the plane of the apex,
// from one side of the cone to the other, and where it is closest to the
// axis, where the azimuth turns the fastest (and the distance from the axis
// has a corner, if it crosses it). The height is a convex function of the
// depth in each piece, so it has at most one fold there.
//
// The light goes to the pixel and the spectrum of the spaxel, which its
// other voxels add to too: one thread adds them in turn, or a warp keeps
// them to add up in order (see LightAdd). Only this voxel writes to its
// other outputs. Out is what it writes (see Output; its line opacity, if
// a.opt has traits, of its shells, as its density traits).
template<Output Out, typename T>
struct SmconeVoxel
{
    const ConeArgs<T>& a;
    const GridArgs<T>& g;
    const FieldsArgs<T>& f;
    int x, y, z;
    // The geometry of the cone (radians), and the centre of the voxel in
    // its frame, where the line of sight is (0, sin incl, cos incl) (see
    // transform_incl)
    T posa, incl, sin_incl, cos_incl, sin_wall, cos_wall;
    T xn, yn, zn;
    // The depth where the next piece of the voxel starts, and its fields
    T start;
    VoxelFields<T> fields;

    constexpr
    SmconeVoxel(
            int x, int y, int z, const ConeArgs<T>& a, const GridArgs<T>& g,
            const FieldsArgs<T>& f)
        : a(a), g(g), f(f), x(x), y(y), z(z)
    {
        posa = a.posa[0] * DEG_TO_RAD<T>;
        incl = a.incl[0] * DEG_TO_RAD<T>;
        sin_incl = std::sin(incl);
        cos_incl = std::cos(incl);
        sin_wall = std::sin(a.wall[0] * DEG_TO_RAD<T>);
        cos_wall = std::cos(a.wall[0] * DEG_TO_RAD<T>);
        start = -half_depth();

        gmodel_voxel_to_sky(x, y, z, g, xn, yn, zn);
        transform_cpos_posa_incl(
                xn, yn, zn, a.xpos[0], a.ypos[0], posa, incl);
    }

    // The half extent of the voxel along the line of sight
    constexpr T
    half_depth() const
    {
        return std::abs(gmodel_plane_length(z, g)) / 2;
    }

    // Evaluate the next piece of the voxel with light, which takes its
    // light (see LightAdd); whether there are more
    template<typename LightT> GBKFIT_INLINE constexpr bool
    next(const LightT& light)
    {
        const T t0 = start;
        T t1 = half_depth();
        // (where it crosses the plane of the apex, and is closest to the
        // axis; neither if it is parallel to them)
        for (const T cut : {-zn / cos_incl, -yn / sin_incl}) {
            if (t0 < cut && cut < t1)
                t1 = cut;
        }
        start = t1;
        piece(t0, t1, light);
        return t1 < half_depth();
    }

    // The height of the point at the depth t, its distance from the
    // mid-surface of the walls: R cos(wall) - |z| sin(wall), R its
    // distance from the axis (of a disk, wall = 90 degrees, -|z|)
    constexpr T
    height(T t) const
    {
        const T yt = yn + t * sin_incl, zt = zn + t * cos_incl;
        return std::sqrt(xn * xn + yt * yt) * cos_wall
                - std::abs(zt) * sin_wall;
    }

    // The change of the height per unit of depth at the depth t
    constexpr T
    slope(T t) const
    {
        const T yt = yn + t * sin_incl, zt = zn + t * cos_incl;
        const T radius = std::sqrt(xn * xn + yt * yt);
        return (radius > 0 ? yt / radius : T(0)) * sin_incl * cos_wall
                - (zt < 0 ? -cos_incl : cos_incl) * sin_wall;
    }

    // The point at the depth t
    constexpr ConePoint<T>
    point(T t) const
    {
        ConePoint<T> p;
        p.x = xn;
        p.y = yn + t * sin_incl;
        p.z = zn + t * cos_incl;
        p.rn = std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z);
        p.rnidx = ring_index(p.rn, a.nrnodes, a.rnodes);
        p.xt = p.x;
        p.yt = p.y;
        if (a.theta0)
            transform_theta0(p.xt, p.yt, a.theta0[0] * DEG_TO_RAD<T>);
        p.theta = std::atan2(p.yt, p.xt);
        p.h = height(t);
        return p;
    }

    // Evaluate the piece of the line of sight from the depth t0 to t1. Its
    // height is that at its ends; the slope of that, linear in the depth,
    // is that of the points of its Gauss-Legendre rule: at an end on the
    // axis, it is not defined.
    template<typename LightT> constexpr void
    piece(T t0, T t1, const LightT& light)
    {
        const T mid = (t0 + t1) / 2;
        const T ymid = yn + mid * sin_incl, zmid = zn + mid * cos_incl;
        if ((zmid > 0 && !a.positive) || (zmid < 0 && !a.negative))
            return;
        PieceEnd<T> e0, e1;
        e0.t = t0;
        e1.t = t1;
        e0.h = height(t0);
        e1.h = height(t1);
        const T gauss = (t1 - t0) / (2 * std::sqrt(T(3)));
        gmodel_piece_gauss_ends(
                slope(mid - gauss), slope(mid + gauss), e0.slope, e1.slope);
        // (its height traits are those of the shell at its middle)
        const T rn = std::sqrt(xn * xn + ymid * ymid + zmid * zmid);
        const int rnidx = ring_index(rn, a.nrnodes, a.rnodes);
        ConePoint<T> lit;
        const T rvalue = gmodel_piece_light(
                e0, e1, rnidx, rn, [&](T t) { return point(t); }, a, lit);
        // (discard pieces with zero density)
        if (!rvalue)
            return;
        emit(rvalue, lit, light);
    }

    // Write the light rvalue at the point p to the outputs: its velocity
    // and dispersion there, its light to light (see LightAdd), dimmed by
    // the opacity in front of it, its maps, and its fields
    template<typename LightT> constexpr void
    emit(T rvalue, const ConePoint<T>& p, const LightT& light)
    {
        // Velocity traits: their speeds, projected on the line of sight,
        // and the systemic velocity
        T vvalue = gmodel_traits_sum<vp_trait<T>, vh_trait<T>>(
                a.vpt, a.vht, p.rnidx, a.rnodes, a.nrnodes,
                p.xt, p.yt, p.rn, p.theta, p.h,
                [&](int i, T value) {
                    return vp_cone_project(
                            value, a.vpt_directions[i], p.x, p.y, p.z, p.rn,
                            incl);
                });
        vvalue += a.vsys ? a.vsys[0] : 0;

        // The velocity as a vector of the grid (if wanted)
        T vvec[3] = {0, 0, 0};
        if (g.vvec_cmp) {
            gmodel_cone_velocity(
                    vvec, a, p.rnidx, p.xt, p.yt, p.z, p.rn, p.theta, p.h);
            if (a.theta0)
                transform_theta0_inverse(
                        vvec[0], vvec[1], a.theta0[0] * DEG_TO_RAD<T>);
            gmodel_vector_to_grid(vvec, posa, incl, g);
        }

        // Dispersion traits (positive, as that of a disk)
        const T dvalue = std::abs(gmodel_traits_sum<dp_trait<T>, dh_trait<T>>(
                a.dpt, a.dht, p.rnidx, a.rnodes, a.nrnodes,
                p.xt, p.yt, p.rn, p.theta, p.h, Unprojected{}));

        // The opacity in front of the light, and the light that it lets
        // through (that of the image, or of the first line)
        constexpr bool dimmed = Out == Output::Dimmed;
        VoxelOpacity<T> opacity;
        if (dimmed)
            opacity = gmodel_voxel_opacity(x, y, z, g);
        const T orvalue = dimmed
                ? rvalue * gmodel_attenuation(
                        opacity, g.nopacity, g.opacity_ratios)
                : rvalue;
        light(x, y, rvalue, orvalue, vvalue, dvalue,
              dimmed ? &opacity : nullptr, g);

        const int idx = index_3d_to_1d(
                x, y, z, g.spat_size[0], g.spat_size[1]);
        gmodel_maps_write(idx, rvalue, orvalue, vvalue, vvec, dvalue, g);
        if constexpr (Out == Output::Fields) {
            fields.add(rvalue, vvalue, dvalue, T(z));
            if (a.opt.uids) {
                gmodel_line_opacity_fields_write(
                        idx, rvalue, p.rnidx, p.xt, p.yt, p.rn, p.theta,
                        a, g, f);
            }
        }
    }

    // Write the fields of the voxel, once its pieces are evaluated: of
    // those, one line (see VoxelFields)
    constexpr void
    finish() const
    {
        if (!(Out == Output::Fields && fields.n > 0))
            return;
        T vvalue = 0, dvalue = 0, pz = 0;
        fields.line(vvalue, dvalue, pz);
        const int idx = index_3d_to_1d(
                x, y, z, g.spat_size[0], g.spat_size[1]);
        gmodel_volume_fields_write(idx, fields.j, vvalue, dvalue, g, f);
    }
};

// Evaluate the voxel (x, y, z) of a smooth cone, its pieces in turn (see
// SmconeVoxel), their light by light
template<Output Out, typename T, typename LightT>
constexpr void
gmodel_smcone_evaluate_voxel(
        int x, int y, int z, const ConeArgs<T>& a, const GridArgs<T>& g,
        const FieldsArgs<T>& f, const LightT& light)
{
    SmconeVoxel<Out, T> voxel(x, y, z, a, g, f);
    while (voxel.next(light)) {}
    voxel.finish();
}

} // namespace gbkfit
