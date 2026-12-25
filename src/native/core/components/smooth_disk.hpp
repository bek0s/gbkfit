#pragma once

// The smooth disk

#include <algorithm>
#include <cmath>

#include "core/compiler.hpp"
#include "core/components/disk_args.hpp"
#include "core/components/disk_kinematics.hpp"
#include "core/components/disk_light.hpp"
#include "core/components/disk_point.hpp"
#include "core/components/grid_args.hpp"
#include "core/components/light.hpp"
#include "core/components/pieces.hpp"
#include "core/components/rings.hpp"
#include "core/indices.hpp"
#include "core/sky.hpp"

namespace gbkfit {

// Call fn with flag as its template argument
template<typename F> void
with_flag(bool flag, F&& fn)
{
    if (flag)
        fn.template operator()<true>();
    else
        fn.template operator()<false>();
}

// Call fn with the output of the kernel of a smooth disk on a grid, with
// fields or not (see with_gmodel_output), whether it has the full
// kinematics (see gmodel_disk_full_kinematics), whether it searches its
// rings (see gmodel_disk_ring_search), and whether it is thick (has height
// traits), as its template arguments: for the drivers, which launch the
// kernel of those. Each kernel has the code of one kind of disk only, thin
// or thick (see SmdiskVoxel), which compiles in half the time.
template<typename T, typename F> void
with_disk_kernel(
        const DiskArgs<T>& a, const GridArgs<T>& g, const FieldsArgs<T>& f,
        F&& fn)
{
    with_gmodel_output(g, f, [&]<Output Out>() {
    with_flag(gmodel_disk_full_kinematics(a), [&]<bool Full>() {
    with_flag(gmodel_disk_ring_search(a), [&]<bool Search>() {
    with_flag(a.rht.uids != nullptr, [&]<bool Thick>() {
        fn.template operator()<Out, Full, Search, Thick>();
    });
    });
    });
    });
}

// The evaluation of the voxel (x, y, z) of a thick smooth disk, or of the
// spaxel (x, y) of a thin one (z = 0), one light at a time.
//
// A thin disk: one ring that passes through the line of sight at a time
// (see gmodel_smdisk_evaluate_ring), the one there of a disk that is not
// loose or tilted, and of one that is, those of ring_crossing (several
// where the rings of a warp overlap on the sky). On a grid with a depth
// axis, its light is in the voxel where its plane crosses the line of
// sight (none if that is outside the grid, though its light still reaches
// the image or spectral cube), dimmed by the opacity in front of that.
//
// A thick disk: one piece of the line of sight through the voxel at a time
// (see gmodel_piece_light), with the kinematics at the centroid of its
// light. The voxel of a plane, a disk that is not loose or tilted and
// whose midplane is not displaced, is one piece: its height is linear in
// the depth. That of another disk has a piece in each ring that passes
// through it (see next_piece): the geometry and the displacements of the
// disk are linear between its nodes only.
//
// The light goes to the pixel and the spectrum of the spaxel, which its
// other voxels add to too: one thread adds them in turn, or a warp keeps
// them to add up in order (see LightAdd). Only this voxel writes to its
// other outputs.
//
// Out is what it writes (see Output), FullKinematics whether it has the
// rarer terms of the kinematics (see gmodel_disk_full_kinematics),
// RingSearch whether it searches the rings of a loose or tilted disk (see
// gmodel_disk_ring_search), and Thick whether the disk is thick (see
// with_disk_kernel).
template<Output Out, bool FullKinematics, bool RingSearch, bool Thick,
         typename T>
struct SmdiskVoxel
{
    const DiskArgs<T>& a;
    const GridArgs<T>& g;
    const FieldsArgs<T>& f;
    int x, y, z;
    // The voxel on the sky, the search of its rings (see RingCrossings),
    // and their fields (see VoxelFields). Of a thick disk that is not a
    // plane, its line of sight in the frames of the last two nodes of the
    // search (see NodeLine), and the node of the ring between them, if a
    // piece of it is left (see next_piece), and its depths.
    T xn, yn, zn;
    RingCrossings<T> search;
    VoxelFields<T> fields;
    NodeLine<T> lines[2];
    int left = 0;
    T left_t0 = 0, left_t1 = 0;

    constexpr
    SmdiskVoxel(
            int x, int y, int z, const DiskArgs<T>& a, const GridArgs<T>& g,
            const FieldsArgs<T>& f)
        : a(a), g(g), f(f), x(x), y(y), z(z)
    {
        gmodel_voxel_to_sky(T(x), T(y), T(z), g, xn, yn, zn);
        if (RingSearch || walks())
        {
            search = ring_crossings_start(
                    xn, yn, zn, Thick, half_depth(), a.nrnodes, a.rnodes,
                    a.loose, a.tilted, a.xpos, a.ypos, a.posa, a.incl,
                    a.ring_bounds);
        }
    }

    // Whether the voxel is split where its line of sight crosses the rings
    // of the nodes: that of a thick disk that is not a plane
    constexpr bool
    walks() const
    {
        return Thick && (RingSearch || a.zpt.uids);
    }

    // The half extent of the voxel along the line of sight
    constexpr T
    half_depth() const
    {
        return std::abs(g.spat_step[2]) / 2;
    }

    // Evaluate the next light of the voxel, if any, with light, which
    // takes it (see LightAdd); whether there may be more
    template<typename LightT> GBKFIT_INLINE constexpr bool
    next(const LightT& light)
    {
        if constexpr (!Thick)
        {
            if constexpr (RingSearch)
            {
                int rnidx = 0;
                T rn = 0;
                if (!ring_crossing(
                        search, rnidx, rn, xn, yn, a.loose, a.tilted,
                        a.nrnodes, a.rnodes, a.xpos, a.ypos,
                        a.posa_incl_sincos))
                    return false;
                gmodel_smdisk_evaluate_ring<Out, FullKinematics, RingSearch>(
                        x, y, xn, yn, zn, rnidx, rn, a, g, f, fields, light);
                return true;
            }
            else
            {
                gmodel_smdisk_evaluate_ring<Out, FullKinematics, RingSearch>(
                        x, y, xn, yn, zn, 1, T(0), a, g, f, fields, light);
                return false;
            }
        }
        else
        {
            // Its next piece, of one call (each call inlines it and the
            // traits of the disk)
            int k = 0;
            T t0 = -half_depth(), t1 = half_depth();
            DiskPoint<T> centre;
            if (walks())
            {
                if (!next_piece(k, t0, t1))
                    return false;
            }
            else
            {
                centre = gmodel_smdisk_point<false>(
                        a, false, xn, yn, zn, 1, T(0));
            }
            piece(k, t0, t1, centre, light);
            return walks();
        }
    }

    // The point at the depth t of the line of sight in the ring of the
    // node k, of its lines in the frames of the nodes k - 1 and k (lines):
    // at the radius where the difference of the radius of a node and that
    // of the point, linear between the nodes, is 0 (see ring_crossing). For
    // k = nrnodes, it is in the tail of the last node, at its radius in the
    // frame of that.
    //
    // The radius is kept within the nodes. In exact arithmetic it is: the
    // differences have opposite signs in the ring. Rounding can give them
    // one sign, or 0 both, where the line of sight crosses both nodes at
    // nearly the same depth, in a warp whose rings overlap.
    constexpr DiskPoint<T>
    ring_point(int k, T t) const
    {
        const T r0 = lines[0].radius(t);
        int index = k - 1;
        T rn = r0;
        if (k < a.nrnodes)
        {
            const T d0 = a.rnodes[k - 1] - r0;
            const T d1 = a.rnodes[k] - lines[1].radius(t);
            // (the share of the way from node k - 1 to k)
            const T share = d0 != d1
                    ? std::min(std::max(d0 / (d0 - d1), T(0)), T(1)) : T(0);
            index = k;
            rn = a.rnodes[k - 1] + (a.rnodes[k] - a.rnodes[k - 1]) * share;
        }
        return gmodel_smdisk_point<true>(a, false, xn, yn, zn + t, index, rn);
    }

    // The ends e0 and e1 (see PieceEnd) of the piece from the depth e0.t to
    // e1.t of the voxel of a plane, of the given point at its centre: the
    // height is linear in the depth, of the slope there
    constexpr void
    plane_ends(
            const DiskPoint<T>& centre, PieceEnd<T>& e0, PieceEnd<T>& e1) const
    {
        const DiskJacobian<T> j = gmodel_disk_jacobian<RingSearch>(a, centre);
        e0.slope = e1.slope = j.area / j.volume;
        e0.volume = e1.volume = j.volume;
        e0.h = centre.h + e0.slope * e0.t;
        e1.h = centre.h + e1.slope * e1.t;
    }

    // The ends e0 and e1 (see PieceEnd) of the piece from the depth e0.t to
    // e1.t in the ring of the node k (see ring_point), and the ring rnidx
    // and the mean radius rn of its Gauss points; false if it is too far
    // from the layer to have light (most are, of a voxel far from it).
    //
    // The heights are those of the points at the ends. The slope of the
    // height and the volume, linear in the depth, are those of the two
    // points of the Gauss-Legendre rule, at sqrt(1/3) of the way from the
    // middle to the ends: within the piece, as at its ends its ring may
    // change (at a node) or its radius be 0 (at the centre, where the
    // azimuth, and so the slope, is not defined).
    //
    // The slopes at the Gauss points are within the bound b of those of
    // the disk (see DiskArgs::ring_bounds), so those at the ends are within
    // (1 + sqrt(3)) b, and the height at the fold, if any, is within
    // (1 + sqrt(3)) b (e1.t - e0.t) / 2 of those at the ends: a piece whose
    // ends are both beyond the light by that, on one side, has none.
    constexpr bool
    ring_ends(int k, PieceEnd<T>& e0, PieceEnd<T>& e1, int& rnidx, T& rn) const
    {
        const T root = std::sqrt(T(3));
        const T mid = (e0.t + e1.t) / 2;
        const T gauss = (e1.t - e0.t) / (2 * root);
        const T far = a.ring_bounds[4]
                + (1 + root) / 2 * a.ring_bounds[5] * (e1.t - e0.t);
        e0.h = ring_point(k, e0.t).h;
        e1.h = ring_point(k, e1.t).h;
        if ((e0.h > far && e1.h > far) || (e0.h < -far && e1.h < -far))
            return false;
        const DiskPoint<T> p0 = ring_point(k, mid - gauss);
        const DiskPoint<T> p1 = ring_point(k, mid + gauss);
        const DiskJacobian<T> j0 = gmodel_disk_jacobian<RingSearch>(a, p0);
        const DiskJacobian<T> j1 = gmodel_disk_jacobian<RingSearch>(a, p1);
        rnidx = p1.rnidx;
        rn = p0.rn / 2 + p1.rn / 2;
        gmodel_piece_gauss_ends(
                j0.area / j0.volume, j1.area / j1.volume, e0.slope, e1.slope);
        gmodel_piece_gauss_ends(j0.volume, j1.volume, e0.volume, e1.volume);
        return true;
    }

    // Evaluate the piece of the line of sight from the depth t0 to t1 in
    // the ring of the node k (see ring_point), or for k = 0 the voxel of a
    // plane, of the point centre (see gmodel_smdisk_point_deeper)
    template<typename LightT> constexpr void
    piece(int k, T t0, T t1, const DiskPoint<T>& centre, const LightT& light)
    {
        PieceEnd<T> e0, e1;
        e0.t = t0;
        e1.t = t1;
        int rnidx = centre.rnidx;
        T rn = centre.rn;
        if (!k)
            plane_ends(centre, e0, e1);
        else if (!ring_ends(k, e0, e1, rnidx, rn))
            return;
        const auto point = [&](T t) {
            return k ? ring_point(k, t)
                     : gmodel_smdisk_point_deeper(a, centre, t);
        };
        DiskPoint<T> lit;
        const T rvalue = gmodel_piece_light(e0, e1, rnidx, rn, point, a, lit);
        // (discard pieces with zero density)
        if (!rvalue)
            return;
        gmodel_smdisk_emit<Out, FullKinematics>(
                x, y, z, T(z), false, rvalue, lit, a, g, f, fields, light);
    }

    // The next piece of the voxel of a thick disk that is not a plane, if
    // any (else false): the node k of its ring (see ring_point), and its
    // depths t0 to t1.
    //
    // The pieces are, of the rings of the nodes in turn, where the line of
    // sight is within exactly one of the rings of the nodes before and
    // after (see depth_pieces), up to two; after the last node, its tail:
    // outside the ring of the last.
    //
    // Where the line of sight is closest to the axis of the node before
    // (see NodeLine), its azimuth turns the fastest, and at the centre
    // (where the radius is 0) the geometry has a corner (the midplane of a
    // loose disk is a cone there): a piece that holds that depth, the only
    // one of its ring, is split there. (One of two holds it only in a warp
    // whose rings overlap: the line of sight is within the ring of the
    // node before there.)
    //
    // A line of sight that is not a number (of parameters out of their
    // range) is one piece, of the light NaN.
    constexpr bool
    next_piece(int& k, T& t0, T& t1)
    {
        if (left)
        {
            k = left;
            t0 = left_t0;
            t1 = left_t1;
            left = 0;
            return true;
        }
        const T half = half_depth();
        while (search.next <= a.nrnodes)
        {
            k = search.next++;
            lines[0] = lines[1];
            if (k < a.nrnodes)
            {
                lines[1] = node_line(
                        xn, yn, zn, half, a.loose, a.tilted, k, a.rnodes[k],
                        a.xpos, a.ypos, a.posa_incl_sincos);
                if (std::isnan(lines[1].xr + lines[1].b))
                {
                    search.next = a.nrnodes + 1;
                    k = std::max(k, 1);
                    t0 = -half;
                    t1 = half;
                    return true;
                }
                // Beyond the reach of the rings, the voxel is inside
                // each: no other passes through it
                if (a.rnodes[k] > search.reach)
                    search.next = a.nrnodes + 1;
            }
            else
            {
                lines[1].lo = -half;
                lines[1].hi = half;
            }
            if (k == search.first)
                continue;
            // (the first piece now, the second left for the next call)
            int n = 0;
            depth_pieces(
                    lines[0].lo, lines[0].hi, lines[1].lo, lines[1].hi,
                    [&](T u0, T u1) {
                        if (n++ == 0)
                        {
                            t0 = u0;
                            t1 = u1;
                        }
                        else
                        {
                            left = k;
                            left_t0 = u0;
                            left_t1 = u1;
                        }
                    });
            if (n == 0)
                continue;
            const T closest = lines[0].closest();
            if (n == 1 && t0 < closest && closest < t1)
            {
                left = k;
                left_t0 = closest;
                left_t1 = t1;
                t1 = closest;
            }
            return true;
        }
        return false;
    }

    // Write the fields of the voxel, once its rings are evaluated: of the
    // layer of a thin disk, wherever its plane crosses the line of sight
    // (even outside the grid), or of the voxel of a thick one; of its
    // rings, one line (see VoxelFields)
    constexpr void
    finish() const
    {
        if (!(Out == Output::Fields && fields.n > 0))
            return;
        T vvalue = 0, dvalue = 0, pz = 0;
        fields.line(vvalue, dvalue, pz);
        if constexpr (!Thick)
        {
            const long long nimage = 1LL * g.spat_size[0] * g.spat_size[1];
            const int idx = index_2d_to_1d(x, y, g.spat_size[0]);
            f.fields[idx] = fields.j;
            f.fields[nimage + idx] = vvalue;
            f.fields[2 * nimage + idx] = dvalue;
            f.fields[3 * nimage + idx] = pz;
        }
        else
        {
            const int idx = index_3d_to_1d(
                    x, y, z, g.spat_size[0], g.spat_size[1]);
            gmodel_volume_fields_write(idx, fields.j, vvalue, dvalue, g, f);
        }
    }
};

// Evaluate the voxel (x, y, z) of a thick smooth disk, or the spaxel (x, y)
// of a thin one (z = 0): its rings in turn, their light by light (see
// SmdiskVoxel)
template<Output Out, bool FullKinematics, bool RingSearch, bool Thick,
         typename T, typename LightT>
constexpr void
gmodel_smdisk_evaluate_spaxel(
        int x, int y, int z, const DiskArgs<T>& a, const GridArgs<T>& g,
        const FieldsArgs<T>& f, const LightT& light)
{
    SmdiskVoxel<Out, FullKinematics, RingSearch, Thick, T> voxel(
            x, y, z, a, g, f);
    while (voxel.next(light)) {}
    voxel.finish();
}

} // namespace gbkfit
