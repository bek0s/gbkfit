#pragma once

// The light of a point of a smooth disk, and of a ring of a thin one

#include <algorithm>
#include <cmath>

#include "core/components/disk_args.hpp"
#include "core/components/disk_kinematics.hpp"
#include "core/components/disk_point.hpp"
#include "core/components/grid_args.hpp"
#include "core/components/light.hpp"
#include "core/components/trait_sums.hpp"
#include "core/indices.hpp"
#include "core/sky.hpp"
#include "core/traits/polar.hpp"

namespace gbkfit {

// The fields of a voxel of a smooth component, or of the layer of a
// thin disk, from its lights (see FieldsArgs::fields): those of the
// rings of a disk that cross it (see ring_crossings_start), or of the
// pieces of the line of sight through it (see SmdiskVoxel and
// SmconeVoxel). They are the sum of the light j, and of the absolute
// light w, times dv and dv^2 + s^2 (dv the velocity relative to that of
// the first, s the dispersion) and times the position along the depth
// axis pz. Several lights make one line of the same light and the same
// mean and variance of velocity, at their mean position (as the clouds
// of a voxel of a Monte Carlo disk do, see
// gmodel_mcdisk_fields_moments); one light keeps its own.
template<typename T>
struct VoxelFields
{
    int n = 0;
    T j = 0, w = 0, wdv = 0, wdv2 = 0, wpz = 0;
    // The velocity, dispersion and position of the first light
    T v = 0, s = 0, pz = 0;

    constexpr void
    add(T rvalue, T vvalue, T dvalue, T pzvalue)
    {
        if (n++ == 0) {
            v = vvalue;
            s = dvalue;
            pz = pzvalue;
        }
        const T weight = std::abs(rvalue);
        const T dv = vvalue - v;
        j += rvalue;
        w += weight;
        wdv += weight * dv;
        wdv2 += weight * (dv * dv + dvalue * dvalue);
        wpz += weight * pzvalue;
    }

    // The velocity, dispersion and position of the line of the lights
    constexpr void
    line(T& vvalue, T& dvalue, T& pzvalue) const
    {
        if (n == 1 || w == 0) {
            vvalue = v;
            dvalue = s;
            pzvalue = pz;
            return;
        }
        const T dv = wdv / w;
        vvalue = v + dv;
        dvalue = std::sqrt(std::max(wdv2 / w - dv * dv, T{0}));
        pzvalue = wpz / w;
    }
};

// Write the light rvalue of a smooth disk at its point p (see DiskPoint)
// to the outputs of the voxel (x, y, z) of a thick disk, or of the
// spaxel (x, y) of a thin one (z = 0), at the position pz along the depth
// axis (in voxels): its velocity and dispersion there, its light to light
// (see LightAdd), dimmed by the opacity in front of it, its maps, its
// fields to fields (see VoxelFields), and of a thick disk, its line
// opacity
template<Output Out, bool FullKinematics, typename T, typename LightT>
constexpr void
gmodel_smdisk_emit(
        int x, int y, int z, T pz, bool is_thin, T rvalue,
        const DiskPoint<T>& p, const DiskArgs<T>& a, const GridArgs<T>& g,
        const FieldsArgs<T>& f, VoxelFields<T>& fields, const LightT& light)
{
    // Velocity traits: their speeds, projected on the line of sight
    // (a thin disk is in its plane: h is not a height)
    T vvalue = gmodel_disk_los_velocity<FullKinematics>(
            a, p.rnidx, p.x, p.y, p.rn, p.theta, p.h,
            is_thin ? T(0) : p.h, p.incl);

    // Apply systemic velocity
    vvalue += p.vsys;

    // The velocity as a vector of the grid (if wanted)
    T vvec[3] = {0, 0, 0};
    if (g.vvec_cmp) {
        gmodel_disk_velocity(
                vvec, a.vpt, a.vht, a.vpt_directions, p.rnidx, a.rnodes,
                a.nrnodes, p.x, p.y, p.rn, p.theta, p.h,
                is_thin ? T(0) : p.h, p.incl,
                FullKinematics ? a.vpress : nullptr);
        gmodel_vector_to_grid(vvec, p.posa, p.incl, g);
    }

    // Dispersion traits, and the dispersion of the vertical equilibrium,
    // on the line of sight
    const T dvalue = gmodel_disk_dispersion<FullKinematics>(
            a, p.rnidx, p.x, p.y, p.rn, p.theta, p.h, p.incl);

    // The opacity in front of the light (that of a thin disk is a layer,
    // which only the opacity in front of it dims), and the light that it
    // lets through (that of the image, or of the first line)
    constexpr bool dimmed = Out == Output::Dimmed;
    VoxelOpacity<T> opacity;
    if (dimmed) {
        opacity = is_thin
                ? gmodel_layer_opacity(x, y, pz, g)
                : gmodel_voxel_opacity(x, y, z, g);
    }
    const T orvalue = dimmed
            ? rvalue * gmodel_attenuation(
                    opacity, g.nopacity, g.opacity_ratios)
            : rvalue;
    light(x, y, rvalue, orvalue, vvalue, dvalue,
          dimmed ? &opacity : nullptr, g);

    // The fields of the layer of a thin disk, wherever its plane crosses
    // the line of sight, and of the voxel of a thick one
    if (Out == Output::Fields) {
        fields.add(rvalue, vvalue, dvalue, pz);
    }

    // The voxel of the 3d outputs (a thin disk outside the grid has none).
    // The position is checked while it is a float: converting one out of
    // the range of int, or NaN, is undefined.
    const T vz = std::rint(pz);
    if (!(vz >= 0 && vz < g.spat_size[2])) {
        return;
    }
    const int idx = index_3d_to_1d(
            x, y, int(vz), g.spat_size[0], g.spat_size[1]);
    gmodel_maps_write(idx, rvalue, orvalue, vvalue, vvec, dvalue, g);

    // The light of the voxel of a thick disk times the coefficient of
    // each line
    if (Out == Output::Fields && !is_thin && a.opt.uids) {
        gmodel_line_opacity_fields_write(
                idx, rvalue, p.rnidx, p.x, p.y, p.rn, p.theta, a, g, f);
    }
}

// Evaluate the ring of the node rnidx at the radius rn of a thin smooth
// disk that passes through the line of sight of the spaxel (x, y), at
// (xn, yn, zn) of the sky (see SmdiskVoxel); rnidx 1 for a disk that is
// not loose or tilted, whose one ring there follows from its plane. It
// gives its light to light (see LightAdd), writes its other outputs, and
// adds its fields to fields (see gmodel_smdisk_emit). FullKinematics and
// RingSearch: those of the kernel (see SmdiskVoxel).
//
// A thin disk is seen at a slant: its light is its surface density over
// the area of the sky that a unit of its area covers. That is |cos incl|
// for a flat disk (seen from either side: above 90 degrees, and at 90 in
// float, the cosine is negative), and more or less than that for a tilted
// or loose one, whose rings change their geometry with the radius (see
// gmodel_smdisk_crossing_area). On a grid with a depth axis, it is where
// its plane crosses the line of sight, at the depth y sin(incl).
template<Output Out, bool FullKinematics, bool RingSearch, typename T,
         typename LightT>
constexpr void
gmodel_smdisk_evaluate_ring(
        int x, int y, T xn, T yn, T zn, int rnidx, T rn,
        const DiskArgs<T>& a, const GridArgs<T>& g, const FieldsArgs<T>& f,
        VoxelFields<T>& fields, const LightT& light)
{
    const DiskPoint<T> p = gmodel_smdisk_point<RingSearch>(
            a, true, xn, yn, zn, rnidx, rn);
    T pz = 0;
    if (g.spat_step[2] != 0) {
        pz = (p.y * std::sin(p.incl) - g.spat_zero[2]) / g.spat_step[2];
    }
    if (!gmodel_selected(
            a.spt, p.rnidx, a.rnodes, a.nrnodes, p.x, p.y, p.rn, p.theta))
        return;
    T rvalue = gmodel_ptraits_sum<rp_trait<T>>(
            a.rpt, p.rnidx, a.rnodes, a.nrnodes, p.x, p.y, p.rn, p.theta);
    if (!rvalue)
        return;
    rvalue /= std::abs(
            RingSearch ? gmodel_smdisk_crossing_area(a, xn, yn, p)
                       : std::cos(p.incl));
    gmodel_smdisk_emit<Out, FullKinematics>(
            x, y, 0, pz, true, rvalue, p, a, g, f, fields, light);
}

} // namespace gbkfit
