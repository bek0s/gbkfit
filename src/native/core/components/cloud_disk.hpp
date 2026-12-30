#pragma once

// The disk of clouds (Monte Carlo)

#include <algorithm>
#include <cmath>
#include <utility>

#include "core/components/disk_args.hpp"
#include "core/components/disk_kinematics.hpp"
#include "core/components/grid_args.hpp"
#include "core/components/light.hpp"
#include "core/components/rings.hpp"
#include "core/components/trait_sums.hpp"
#include "core/constants.hpp"
#include "core/fixed_sums.hpp"
#include "core/indices.hpp"
#include "core/math/basics.hpp"
#include "core/random.hpp"
#include "core/sky.hpp"
#include "core/traits/distortion.hpp"
#include "core/traits/height.hpp"
#include "core/traits/nodes.hpp"
#include "core/traits/polar.hpp"
#include "core/traits/polar_sampling.hpp"

namespace gbkfit {

// The cells of an axis of the grid that a cloud of a Monte Carlo disk
// shares its light among, and their weights: its nearest cell (N = 1), or
// the two around it by linear weights (N = 2; see MCDiskArgs::linear). A
// cell off the axis is -1.
template<typename T, int N>
struct CloudCells
{
    int cell[N];
    T weight[N];
};

// The cells of an axis of the grid, of the given size, that a cloud at
// the position p (in cells) shares its light among (see CloudCells), and
// whether any is on the axis. The position is compared as a float:
// converting one out of the range of int (e.g. of a heavy-tailed height),
// or NaN, is undefined.
template<int N, typename T> constexpr bool
gmodel_mcdisk_cells(T p, int size, CloudCells<T, N>& cells)
{
    const T first = N == 1 ? std::rint(p) : std::floor(p);
    const T w1 = p - first;
    bool any = false;
    for (int i = 0; i < N; ++i) {
        const T c = first + i;
        const bool on = c >= 0 && c < size;
        cells.cell[i] = on ? int(c) : -1;
        cells.weight[i] = N == 1 ? T{1} : i ? w1 : 1 - w1;
        any = any || on;
    }
    return any;
}

// What a cloud of a Monte Carlo disk writes to the cells that its light
// falls in (see gmodel_mcdisk_write_light and gmodel_mcdisk_write_voxel):
// its light (signed), its velocity and dispersion on the line of sight,
// its velocity as a vector of the grid (if wanted), and the coefficient
// of the line opacity of each line (if it writes fields and the disk has
// opacity traits)
template<typename T>
struct CloudValues
{
    T rvalue = 0;
    T vvalue = 0;
    T dvalue = 0;
    T vvec[3] = {0, 0, 0};
    T coefficients[TRAIT_NUM_MAX];
};

// Add the share of the light of a cloud of a Monte Carlo disk that falls
// in the spectrum (x, y) to the sums of the image and the spectral cube
// of the grid (see CloudSums): its part in each of its planes z (see
// CloudCells) dimmed by the opacity of its voxel, if the grid has
// opacity; without, depth does not change the light, and the parts are
// one write.
template<auto AtomicAddWordT, int N, typename T>
constexpr void
gmodel_mcdisk_write_light(
        int x, int y, const CloudCells<T, N>& z, T share,
        const CloudValues<T>& c, const GridArgs<T>& g, const CloudSums<T>& s,
        Output output)
{
    const auto write = [&](T rvalue, T orvalue, const VoxelOpacity<T>* o) {
        if (g.image) {
            fixed_add<AtomicAddWordT>(
                    s.image, index_2d_to_1d(x, y, g.spat_size[0]),
                    orvalue * g.image_scale);
        }
        if (g.scube) {
            gmodel_spectrum_lines(
                    [&](int zs, T value) {
                        fixed_add<AtomicAddWordT>(
                                s.scube,
                                index_3d_to_1d(
                                        x, y, zs,
                                        g.spat_size[0], g.spat_size[1]),
                                value);
                    },
                    rvalue, c.vvalue, c.dvalue, o, g);
        }
    };
    if (output != Output::Dimmed) {
        T weight = 0;
        for (int k = 0; k < N; ++k) {
            if (z.cell[k] >= 0)
                weight += z.weight[k];
        }
        const T rvalue = c.rvalue * share * weight;
        write(rvalue, rvalue, nullptr);
        return;
    }
    for (int k = 0; k < N; ++k) {
        if (z.cell[k] < 0)
            continue;
        const T rvalue = c.rvalue * share * z.weight[k];
        const VoxelOpacity<T> opacity = gmodel_voxel_opacity(
                x, y, z.cell[k], g);
        const T orvalue = rvalue * gmodel_attenuation(
                opacity, g.nopacity, g.opacity_ratios);
        write(rvalue, orvalue, &opacity);
    }
}

// Add the share of the light of a cloud of a Monte Carlo disk that falls
// in the voxel (x, y, z) to the sums of the 3d outputs of the grid and of
// its fields (see CloudSums and gmodel_mcdisk_evaluate_cloud)
template<auto AtomicAddWordT, typename T>
constexpr void
gmodel_mcdisk_write_voxel(
        int x, int y, int z, T share, const CloudValues<T>& c,
        const DiskArgs<T>& a, const GridArgs<T>& g, const CloudSums<T>& s,
        Output output)
{
    const T rvalue = c.rvalue * share;
    const int idx = index_3d_to_1d(x, y, z, g.spat_size[0], g.spat_size[1]);
    const long long nspat = 1LL * g.spat_size[0] * g.spat_size[1]
            * g.spat_size[2];

    if (g.rdata) {
        fixed_add<AtomicAddWordT>(s.rdata, idx, rvalue * g.rdata_scale);
    }
    if (g.rdata_cmp) {
        fixed_add<AtomicAddWordT>(s.rdata_cmp, idx, rvalue);
    }
    // The light after the opacity in front of it
    if (g.ordata || g.ordata_cmp) {
        const T orvalue = output == Output::Dimmed
                ? rvalue * gmodel_attenuation(
                        gmodel_voxel_opacity(x, y, z, g),
                        g.nopacity, g.opacity_ratios)
                : rvalue;
        if (g.ordata) {
            fixed_add<AtomicAddWordT>(s.ordata, idx, orvalue);
        }
        if (g.ordata_cmp) {
            fixed_add<AtomicAddWordT>(s.ordata_cmp, idx, orvalue);
        }
    }
    // The clouds of a voxel add to the means of its velocity and dispersion
    const T weight = std::abs(rvalue);
    if (g.vdata_cmp) {
        fixed_add_weighted<AtomicAddWordT>(
                s.vdata_cmp, idx, weight, c.vvalue);
    }
    if (g.vvec_cmp) {
        for (int i = 0; i < 3; ++i) {
            fixed_add_weighted<AtomicAddWordT>(
                    s.vvec_cmp, i * nspat + idx, weight, c.vvec[i]);
        }
    }
    if (g.ddata_cmp) {
        fixed_add_weighted<AtomicAddWordT>(
                s.ddata_cmp, idx, weight, c.dvalue);
    }
    if (g.vdweight_cmp) {
        fixed_add<AtomicAddWordT>(s.vdweight_cmp, idx, weight);
    }
    // The moments of the clouds of the voxel (see
    // gmodel_mcdisk_fields_moments), and their light times the coefficient
    // of each line
    if (output == Output::Fields) {
        const int nk = gmodel_fields_lines(a, g);
        const T dv = c.vvalue - gmodel_fields_vref(a);
        fixed_add<AtomicAddWordT>(s.fields, idx, rvalue);
        fixed_add_weighted<AtomicAddWordT>(
                s.fields, nspat + idx, weight, dv);
        fixed_add_weighted<AtomicAddWordT>(
                s.fields, 2 * nspat + idx, weight,
                dv * dv + c.dvalue * c.dvalue);
        for (int l = 0; l < nk; ++l) {
            fixed_add_weighted<AtomicAddWordT>(
                    s.fields, (3 + l) * nspat + idx, rvalue,
                    c.coefficients[l]);
        }
        fixed_add<AtomicAddWordT>(s.fields, (3 + nk) * nspat + idx, weight);
    }
}

// Evaluate the cloud ci of a Monte Carlo disk: the output of the grid
// and its fields (see gmodel_output; its line opacity, if a.opt has
// traits), with the rarer terms of the kinematics if it has them (see
// gmodel_disk_rare_terms), and its velocity as a vector, if wanted
// (g.vvec_cmp). One kernel for all of them, unlike the smooth components:
// measured on a GPU, the Monte Carlo disk runs about 10 % faster so than
// as a kernel for each. A kernel for each deposit of its light (Linear,
// see MCDiskArgs::linear), though: on a GPU, the nearest cell runs 1.4 %
// slower with the code of both. The cloud adds to the sums of mc (see
// CloudSums) by AtomicAddWordT (see fixed_add), which the kernel then
// adds to the outputs (see fixed_merge).
template<auto AtomicAddWordT, bool Linear, typename T>
constexpr void
gmodel_mcdisk_evaluate_cloud(
        int ci, const DiskArgs<T>& a, const GridArgs<T>& g,
        const MCDiskArgs<T>& mc, const FieldsArgs<T>& f)
{
    int rnidx = 0, tidx = 0;
    const T* rpt_cptr = a.rpt.cvalues;
    const T* rpt_pptr = a.rpt.pvalues;
    const T* rht_cptr = a.rht.cvalues;
    const T* rht_pptr = a.rht.pvalues;
    T xd = 0, yd = 0, zd = 0, rd = 0, theta = 0, sign = 1;
    T vsysi = 0, xposi = 0, yposi = 0, posai = 0, incli = 0;
    T rvalue = 0, zvalue = 0;

    // Find the pool of the cloud, and its flux: that of the clouds of the
    // pool, or the rest of the flux of the pool, of its last cloud
    while (ci >= mc.ncloudscsum[rnidx]) {
        rnidx++;
    }
    rvalue = ci == mc.ncloudscsum[rnidx] - 1
            ? mc.last_cloud_flux[rnidx] : mc.cloud_flux[rnidx];

    // Its own stream of random numbers: of its index in its pool and the
    // pool, so that a change of the number of clouds of a pool (with its
    // flux) leaves the clouds of the other pools as they are, and its
    // own others (quasi-random, the first n of a pool are spread evenly
    // over it for any n)
    const int first = rnidx > 0 ? mc.ncloudscsum[rnidx - 1] : 0;
    RNG<T> rng(mc.seed, ci - first, rnidx, mc.quasi);

    // Find which trait and pool the cloud belongs to: of each trait, one
    // pool for the disk within its last node, or one for each of its rings
    // (centred on the subnodes between the first and the last), and one
    // for its tail beyond the last node, if it has one (see rp_trait_tail)
    int rings = 0;
    for (tidx = 0; tidx < a.rpt.n; ++tidx)
    {
        rings = mc.has_analytical_integral[tidx] ? 1 : a.nrnodes - 2;
        const int size = rings + rp_trait_has_tail(a.rpt.uids[tidx]);
        if (rnidx < size)
            break;
        rnidx -= size;
        rpt_cptr += a.rpt.ccounts[tidx];
        rpt_pptr += a.rpt.pcounts[tidx];
        rht_cptr += a.rht.ccounts[tidx];
        rht_pptr += a.rht.pcounts[tidx];
    }

    // Density polar trait
    if (rnidx < rings)
        rp_trait_rnd<T>(
                sign, rd, theta, rng,
                a.rpt.uids[tidx], rpt_cptr, rpt_pptr,
                rnidx, a.rnodes, a.nrnodes);
    else
        rp_trait_tail_rnd<T>(
                sign, rd, theta, rng,
                a.rpt.uids[tidx], rpt_cptr, rpt_pptr,
                a.rnodes, a.nrnodes);

    // The sign of the trait at the cloud, relative to that of the flux of
    // its pool (e.g. of a harmonic)
    rvalue *= sign;

    // Convert to surface brightness
    rvalue /= g.spat_step[0] * g.spat_step[1];

    // Calculate cartesian coordinates on disk plane.
    xd = rd * std::cos(theta);
    yd = rd * std::sin(theta);

    // The ring of the cloud (that of its pool is not: e.g. a trait with an
    // analytical integral has one pool, and a pool of a ring is half a
    // ring off its interval of nodes)
    rnidx = ring_index(rd, a.nrnodes, a.rnodes);

    // Selection traits
    if (!gmodel_selected(a.spt, rnidx, a.rnodes, a.nrnodes, xd, yd, rd, theta))
        return;

    // Density height trait: the height of the cloud above the midplane (a
    // cloud of a profile that is none, at a NaN height, is discarded below)
    rh_trait_rnd<T>(
                zd, rng, a.rht.uids[tidx], rht_cptr, rht_pptr,
                rnidx, a.rnodes, a.nrnodes, rd);
    const T height = zd;

    // Vertical distortion traits
    if (a.zpt.uids)
    {
        zvalue = gmodel_ptraits_sum<zp_trait<T>>(
                a.zpt, rnidx, a.rnodes, a.nrnodes, xd, yd, rd, theta);

        // The distortion displaces the midplane
        zd += zvalue;
    }

    vsysi = !a.vsys ? 0
            : a.loose ? nodewise(rd, rnidx, a.rnodes, a.vsys) : a.vsys[0];
    xposi = a.loose ? nodewise(rd, rnidx, a.rnodes, a.xpos) : a.xpos[0];
    yposi = a.loose ? nodewise(rd, rnidx, a.rnodes, a.ypos) : a.ypos[0];
    posai = a.tilted ? nodewise(rd, rnidx, a.rnodes, a.posa) : a.posa[0];
    incli = a.tilted ? nodewise(rd, rnidx, a.rnodes, a.incl) : a.incl[0];
    posai *= DEG_TO_RAD<T>;
    incli *= DEG_TO_RAD<T>;

    T xn = xd, yn = yd, zn = zd;
    if (a.theta0)
        transform_theta0_inverse(xn, yn, gmodel_disk_theta0(a, rnidx, rd));
    transform_cpos_posa_incl_inverse(xn, yn, zn, xposi, yposi, posai, incli);

    // world-to-image transform
    transform_rh_rotate_z(xn, yn, xn, yn, -g.spat_rota * DEG_TO_RAD<T>);

    // The cells that its light falls in along each axis, and their
    // weights: along z, the planes of the slab. Discard the clouds whose
    // light falls outside the cube.
    constexpr int N = Linear ? 2 : 1;
    CloudCells<T, N> xs, ys, zs;
    const bool inside =
            gmodel_mcdisk_cells(
                    (xn - g.spat_zero[0]) / g.spat_step[0], g.spat_size[0],
                    xs)
            && gmodel_mcdisk_cells(
                    (yn - g.spat_zero[1]) / g.spat_step[1], g.spat_size[1],
                    ys)
            && gmodel_mcdisk_cells(
                    (zn - g.spat_zero[2]) / g.spat_step[2] - g.slab_zero,
                    g.spat_size[2], zs);
    if (!inside) {
        return;
    }

    CloudValues<T> c;
    c.rvalue = rvalue;

    // Velocity traits: their speeds, projected on the line of sight
    const bool rare = gmodel_disk_rare_terms(a);
    c.vvalue = rare
            ? gmodel_disk_los_velocity<true>(
                    a, rnidx, xd, yd, rd, theta, height, height, incli)
            : gmodel_disk_los_velocity<false>(
                    a, rnidx, xd, yd, rd, theta, height, height, incli);

    // Apply systemic velocity
    c.vvalue += vsysi;

    // The velocity as a vector of the grid (if wanted)
    if (g.vvec_cmp) {
        gmodel_disk_frame_velocity<true>(
                c.vvec, a, rnidx, xd, yd, rd, theta, height, height, incli);
        gmodel_vector_to_grid(c.vvec, posai, incli, g);
    }

    // Dispersion traits, and the dispersion of the vertical equilibrium,
    // on the line of sight
    c.dvalue = rare
            ? gmodel_disk_dispersion<true>(
                    a, rnidx, xd, yd, rd, theta, height, incli)
            : gmodel_disk_dispersion<false>(
                    a, rnidx, xd, yd, rd, theta, height, incli);

    // The coefficient of the line opacity of each line at the cloud
    const Output output = gmodel_output(g, f);
    if (output == Output::Fields && a.opt.uids) {
        gmodel_line_opacity(
                c.coefficients, rnidx, xd, yd, rd, theta, a, g.nlines);
    }

    // Its light to each spectrum it falls in, and to each voxel
    for (int j = 0; j < N; ++j) {
        for (int i = 0; i < N; ++i) {
            if (xs.cell[i] < 0 || ys.cell[j] < 0)
                continue;
            const T share = xs.weight[i] * ys.weight[j];
            gmodel_mcdisk_write_light<AtomicAddWordT>(
                    xs.cell[i], ys.cell[j], zs, share, c, g, mc.sums,
                    output);
            for (int k = 0; k < N; ++k) {
                if (zs.cell[k] < 0)
                    continue;
                gmodel_mcdisk_write_voxel<AtomicAddWordT>(
                        xs.cell[i], ys.cell[j], zs.cell[k],
                        share * zs.weight[k], c, a, g, mc.sums, output);
            }
        }
    }
}

// Call fn(plane, output) with each plane of the sums of a Monte Carlo
// disk (see CloudSums) and its output of g, of those that g has (the
// fields aside, see gmodel_mcdisk_fields_moments)
template<typename T, typename F> constexpr void
gmodel_mcdisk_outputs(const CloudSums<T>& s, const GridArgs<T>& g, F fn)
{
    const std::pair<const FixedPlane<T>&, T*> planes[] = {
        {s.image, g.image}, {s.scube, g.scube},
        {s.rdata, g.rdata}, {s.rdata_cmp, g.rdata_cmp},
        {s.ordata, g.ordata}, {s.ordata_cmp, g.ordata_cmp},
        {s.vdata_cmp, g.vdata_cmp}, {s.ddata_cmp, g.ddata_cmp},
        {s.vdweight_cmp, g.vdweight_cmp}, {s.vvec_cmp, g.vvec_cmp}};
    for (const auto& [plane, output] : planes) {
        if (output)
            fn(plane, output);
    }
}

// Turn the moments of the clouds of a Monte Carlo disk in the voxel idx,
// from the sums of its fields (see CloudSums), into its fields (see
// FieldsArgs::fields): the sum of their light (j) and the light times the
// coefficient of each line as they are, and from the sums of their
// absolute light times dv, times dv^2 + s^2 and alone (the last plane of
// the sums), where dv is their velocity relative to gmodel_fields_vref,
// the velocity and the dispersion of one line of the same mean and
// variance as the sum of their lines (weighted by their absolute light).
// A voxel without clouds gets 0. The sums are set back to 0.
template<typename T> constexpr void
gmodel_mcdisk_fields_moments(
        long long idx, const DiskArgs<T>& a, const GridArgs<T>& g,
        const FieldsArgs<T>& f, const FixedPlane<T>& sums)
{
    const long long nspat = 1LL * g.spat_size[0] * g.spat_size[1]
            * g.spat_size[2];
    const int nk = gmodel_fields_lines(a, g);
    for (int k = 0; k < 3 + nk; ++k)
        f.fields[k * nspat + idx] = fixed_take<T>(sums, k * nspat + idx);
    const T weight = fixed_take<T>(sums, (3 + nk) * nspat + idx);
    T& v = f.fields[nspat + idx];
    T& s = f.fields[2 * nspat + idx];
    if (weight == 0) {
        v = s = 0;
        return;
    }
    const T dv = v / weight;
    s = std::sqrt(std::max(s / weight - dv * dv, T{0}));
    v = gmodel_fields_vref(a) + dv;
}

} // namespace gbkfit
