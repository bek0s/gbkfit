#pragma once

// The light of a component: its lines, its opacity, and how it is written
// to the outputs

#include <algorithm>
#include <cmath>

#include "core/components/disk_args.hpp"
#include "core/components/grid_args.hpp"
#include "core/constants.hpp"
#include "core/indices.hpp"
#include "core/math/distributions.hpp"
#include "core/traits/polar.hpp"

namespace gbkfit {

// The channels [cmin, cmax] of [c0, c1) where a line of the given centre
// and dispersion (in the units of the spectral axis) has most of its flux
// (within LINE_WIDTH_MULTIPLIER dispersions); false if there are none. A
// line of a centre or dispersion that is not a number (e.g. of parameters
// out of their range) is in every channel: it makes them NaN, as a flux
// that is not a number does, so that it is seen.
template<typename T> constexpr bool
gmodel_line_range(
        T centre, T sigma, int c0, int c1, T spec_step, T spec_zero,
        int& cmin, int& cmax)
{
    if (std::isnan(centre) || std::isnan(sigma))
    {
        cmin = c0;
        cmax = c1 - 1;
        return c0 < c1;
    }
    // The channels are clamped before they become ints: converting a
    // float out of the range of int is undefined.
    const T lo = std::max<T>(std::rint(
            (centre - sigma * LINE_WIDTH_MULTIPLIER<T> - spec_zero)
            / spec_step), c0);
    const T hi = std::min<T>(std::rint(
            (centre + sigma * LINE_WIDTH_MULTIPLIER<T> - spec_zero)
            / spec_step), c1 - 1);
    if (lo > hi)
        return false;
    cmin = lo;
    cmax = hi;
    return true;
}

// The light of a line of the given flux, centre and dispersion in its
// channels, one after the other from cmin (see gmodel_line_range): the
// mean of the line over each channel (the cube holds flux per unit
// velocity), which conserves the flux of lines of any width, including
// 0. The channels share their edges, so each channel needs one tail of
// the line (see gauss_mass: precise far in its wings too). A line of
// a centre or dispersion that is not a number is NaN in every channel.
template<typename T>
struct LineChannels
{
    LineChannels() = default;

    constexpr
    LineChannels(
            T flux, T centre, T sigma, int cmin, T spec_step, T spec_zero)
        : flux(flux), centre(centre), sigma(sigma), spec_step(spec_step),
          spec_zero(spec_zero), c(cmin),
          nan(std::isnan(centre) || std::isnan(sigma))
    {
        if (!nan) {
            edge_lo = gauss_tail_at(
                    spec_zero + (cmin - T{0.5}) * spec_step, centre, sigma);
        }
    }

    // The light in the next channel
    constexpr T
    next()
    {
        if (nan)
            return T(NAN);
        const auto edge_hi = gauss_tail_at(
                spec_zero + (c++ + T{0.5}) * spec_step, centre, sigma);
        const T value = flux * gauss_mass(edge_lo, edge_hi) / spec_step;
        edge_lo = edge_hi;
        return value;
    }

    T flux = 0, centre = 0, sigma = 0, spec_step = 0, spec_zero = 0;
    int c = 0;
    bool nan = false;
    GaussTail<T> edge_lo{};
};

// Give add(c, value) the light of a line of the given flux, centre and
// dispersion in each channel c of [cmin, cmax] (see LineChannels)
template<typename T, typename AddT> constexpr void
gmodel_line_channels(
        T flux, T centre, T sigma, int cmin, int cmax,
        T spec_step, T spec_zero, AddT add)
{
    LineChannels<T> line(flux, centre, sigma, cmin, spec_step, spec_zero);
    for (int c = cmin; c <= cmax; ++c)
        add(c, line.next());
}

// Turn the optical depth of each voxel of the spaxel (x, y) of an opacity
// cube, of the given size, into the optical depth from the viewer to the
// far side of the voxel: a running sum along z, from the voxel nearest
// the viewer (see gmodel_attenuation)
template<typename T> constexpr void
gmodel_opacity_accumulate(
        int x, int y, int size_x, int size_y, int size_z, T* opacity)
{
    T tau = 0;
    for (int z = 0; z < size_z; ++z)
    {
        const int idx = index_3d_to_1d(x, y, z, size_x, size_y);
        tau += opacity[idx];
        opacity[idx] = tau;
    }
}

// The optical depth from the viewer to the position pz along the line of
// sight of the spaxel (x, y), in voxels (the voxel z spans pz from z - 0.5
// to z + 0.5), with the absorbers of each voxel spread uniformly along it.
// The opacity cube holds the optical depth from the viewer to the far side
// of each voxel (see gmodel_opacity_accumulate). It is 0 in front of the
// grid, and that of the whole line of sight behind it.
template<typename T> constexpr T
gmodel_optical_depth(int x, int y, T pz, const T* opacity, const int* size)
{
    if (std::isnan(pz))
        return pz;
    // The position from the near side of the grid, and its voxel
    const T p = std::min(std::max(pz + T{0.5}, T{0}), T(size[2]));
    const int z = std::min(int(p), size[2] - 1);
    const T tau_front = z > 0
            ? opacity[index_3d_to_1d(x, y, z - 1, size[0], size[1])]
            : T{0};
    const T tau_own =
            opacity[index_3d_to_1d(x, y, z, size[0], size[1])] - tau_front;
    return tau_front + (p - z) * tau_own;
}

// What the kernel of a component writes: its light, its light dimmed by
// the opacity in front of it (see GridArgs::opacity), or instead the fields
// of the march of radiative transfer (see FieldsArgs::fields), with its
// line opacity if it has some. A template parameter of the kernels of the
// smooth components, so that each has the code of its output alone: on a
// GPU, the code of the others would cost the registers of the slowest.
enum class Output { Light, Dimmed, Fields };

// The output of the kernel of a component on a grid, with fields or not
// (see Output)
template<typename T> constexpr Output
gmodel_output(const GridArgs<T>& g, const FieldsArgs<T>& f)
{
    return f.fields ? Output::Fields
            : g.opacity ? Output::Dimmed
            : Output::Light;
}

// Call fn with flag as its template argument
template<typename F> void
with_flag(bool flag, F&& fn)
{
    if (flag)
        fn.template operator()<true>();
    else
        fn.template operator()<false>();
}

// Call fn with the output of the kernel of a component on a grid, with
// fields or not (see gmodel_output), as its template argument: for the
// drivers, which launch the kernel of that output
template<typename T, typename F> void
with_gmodel_output(const GridArgs<T>& g, const FieldsArgs<T>& f, F&& fn)
{
    switch (gmodel_output(g, f)) {
    case Output::Fields:
        fn.template operator()<Output::Fields>();
        break;
    case Output::Dimmed:
        fn.template operator()<Output::Dimmed>();
        break;
    case Output::Light:
        fn.template operator()<Output::Light>();
        break;
    }
}

// The opacity that the light of a voxel crosses, in each cube of opacity
// (see GridArgs::opacity): the optical depth of the voxels in front of it
// (front), and that of the absorbers of the voxel itself (own), which are
// mixed uniformly with its emitters. Only the values of the cubes are set
// (not zeroed first: the kernels without opacity would pay for it).
template<typename T>
struct VoxelOpacity
{
    T front[OPACITY_NUM_MAX];
    T own[OPACITY_NUM_MAX];
};

// The opacity of the voxel (x, y, z) (see VoxelOpacity)
template<typename T> constexpr VoxelOpacity<T>
gmodel_voxel_opacity(int x, int y, int z, const GridArgs<T>& g)
{
    const long long nspat = 1LL * g.spat_size[0] * g.spat_size[1]
            * g.spat_size[2];
    VoxelOpacity<T> o;
    for (int k = 0; k < g.nopacity; ++k)
    {
        const T* opacity = g.opacity + k * nspat;
        o.front[k] = z > 0
                ? opacity[index_3d_to_1d(
                        x, y, z - 1, g.spat_size[0], g.spat_size[1])]
                : T{0};
        o.own[k] = opacity[index_3d_to_1d(
                x, y, z, g.spat_size[0], g.spat_size[1])] - o.front[k];
    }
    return o;
}

// The opacity of a thin layer at the position pz along the line of sight
// of the spaxel (x, y) (see gmodel_optical_depth): all of it in front
template<typename T> constexpr VoxelOpacity<T>
gmodel_layer_opacity(int x, int y, T pz, const GridArgs<T>& g)
{
    const long long nspat = 1LL * g.spat_size[0] * g.spat_size[1]
            * g.spat_size[2];
    VoxelOpacity<T> o;
    for (int k = 0; k < g.nopacity; ++k)
    {
        o.front[k] = gmodel_optical_depth(
                x, y, pz, g.opacity + k * nspat, g.spat_size);
        o.own[k] = 0;
    }
    return o;
}

// The optical depth of the opacity o of n cubes in front of the light and
// of its own voxel, at the wavelength of the light: ratios has the ratio
// of each cube there (a row of GridArgs::opacity_ratios)
template<typename T> constexpr void
gmodel_optical_depths(
        const VoxelOpacity<T>& o, int n, const T* ratios,
        T& tau_front, T& tau_own)
{
    tau_front = 0;
    tau_own = 0;
    for (int k = 0; k < n; ++k)
    {
        tau_front += ratios[k] * o.front[k];
        tau_own += ratios[k] * o.own[k];
    }
}

// The fraction of the light of a voxel that reaches the viewer through
// the optical depth in front of the voxel, and on average (1 - exp(-tau))
// / tau of it through the absorbers of the voxel of optical depth tau,
// which are mixed uniformly with its emitters
template<typename T> constexpr T
gmodel_transmission(T tau_front, T tau_own)
{
    const T own = tau_own != 0 ? -std::expm1(-tau_own) / tau_own : T{1};
    return std::exp(-tau_front) * own;
}

// The fraction of the light that reaches the viewer, who is before the
// first voxel along z (the velocities along +z recede from the viewer),
// through the opacity o of n cubes, with ratios their ratios at the
// wavelength of the light (see gmodel_optical_depths and
// gmodel_transmission)
template<typename T> constexpr T
gmodel_attenuation(const VoxelOpacity<T>& o, int n, const T* ratios)
{
    T tau_front, tau_own;
    gmodel_optical_depths(o, n, ratios, tau_front, tau_own);
    return gmodel_transmission(tau_front, tau_own);
}

// The emission line l (see GridArgs::lines) of light of the given flux,
// velocity and dispersion, on the spectral axis of g: its flux, centre
// and dispersion. The opacity o (if not null) dims it with its row of
// ratios (see GridArgs::opacity_ratios).
template<typename T> constexpr void
gmodel_spectrum_line(
        int l, T rvalue, T vvalue, T dvalue, const VoxelOpacity<T>* o,
        const GridArgs<T>& g, T& flux, T& centre, T& sigma)
{
    const T offset = g.lines[3 * l];
    const T scale = g.lines[3 * l + 1];
    const T lvalue = o
            ? rvalue * gmodel_attenuation(
                    *o, g.nopacity, g.opacity_ratios + l * g.nopacity)
            : rvalue;
    flux = lvalue * g.lines[3 * l + 2];
    centre = offset + scale * vvalue;
    sigma = scale * dvalue;
}

// Give add(z, value) the emission lines (see gmodel_spectrum_line) of
// light of the given flux, velocity and dispersion in each channel z of a
// spectrum of the spectral axis of g (see gmodel_line_range and
// gmodel_line_channels)
template<typename T, typename AddT> constexpr void
gmodel_spectrum_lines(
        AddT add, T rvalue, T vvalue, T dvalue, const VoxelOpacity<T>* o,
        const GridArgs<T>& g)
{
    for (int l = 0; l < g.nlines; ++l)
    {
        T flux, centre, sigma;
        gmodel_spectrum_line(
                l, rvalue, vvalue, dvalue, o, g, flux, centre, sigma);
        int zmin, zmax;
        if (gmodel_line_range(
                centre, sigma, 0, g.spec_size, g.spec_step, g.spec_zero,
                zmin, zmax)) {
            gmodel_line_channels(
                    flux, centre, sigma, zmin, zmax, g.spec_step,
                    g.spec_zero, add);
        }
    }
}

// Add the light of a point of the given density (rvalue), velocity and
// dispersion to the pixel (x, y) of the image and to the spectrum (x, y) of
// the spectral cube of g (those it has), by AddFunT: its light after the
// opacity in front of it (orvalue) to the image, and its lines dimmed by
// the opacity o (if not null; see gmodel_spectrum_lines) to the spectral
// cube
template<auto AddFunT, typename T> constexpr void
gmodel_light_write(
        int x, int y, T rvalue, T orvalue, T vvalue, T dvalue,
        const VoxelOpacity<T>* o, const GridArgs<T>& g)
{
    if (g.image) {
        AddFunT(&g.image[index_2d_to_1d(x, y, g.spat_size[0])],
                orvalue * g.image_scale);
    }
    if (g.scube) {
        gmodel_spectrum_lines(
                [&](int z, T value) {
                    AddFunT(&g.scube[index_3d_to_1d(
                            x, y, z, g.spat_size[0], g.spat_size[1])],
                            value);
                },
                rvalue, vvalue, dvalue, o, g);
    }
}

// What takes the light of the points of a smooth component (see
// gmodel_smdisk_evaluate_spaxel, gmodel_smcone_evaluate_voxel and
// gmodel_smspheroid_evaluate_voxel), as light(x, y, rvalue, orvalue,
// vvalue, dvalue, o, g) of gmodel_light_write: LightAdd adds it to the
// outputs of g at once, by AddFunT. (A GPU kernel can keep it instead,
// to add up the light of the voxels of a spaxel in a fixed order.)
template<auto AddFunT>
struct LightAdd
{
    template<typename T> constexpr void
    operator()(
            int x, int y, T rvalue, T orvalue, T vvalue, T dvalue,
            const VoxelOpacity<T>* o, const GridArgs<T>& g) const
    {
        gmodel_light_write<AddFunT>(
                x, y, rvalue, orvalue, vvalue, dvalue, o, g);
    }
};

// Add a point of a smooth component to the maps of its voxel idx, which
// only the points of that voxel (e.g. the overlapping rings of a warped
// disk) add to: its density (rvalue) to rdata (times rdata_scale, added to
// those of the other components) and rdata_cmp, its density after the
// opacity in front of it (orvalue) to ordata and ordata_cmp, and its
// velocity, its velocity as a vector (vvec) and its dispersion, weighted
// by its absolute density, to vdata_cmp, vvec_cmp, ddata_cmp and their
// weight vdweight_cmp, of which the maps are the means (see GridArgs; the
// maps start at 0)
template<typename T> constexpr void
gmodel_maps_write(int idx, T rvalue, T orvalue, T vvalue, const T* vvec,
                  T dvalue, const GridArgs<T>& g)
{
    if (g.rdata) {
        g.rdata[idx] += rvalue * g.rdata_scale;
    }
    if (g.rdata_cmp) {
        g.rdata_cmp[idx] += rvalue;
    }
    if (g.ordata) {
        g.ordata[idx] += orvalue;
    }
    if (g.ordata_cmp) {
        g.ordata_cmp[idx] += orvalue;
    }
    if (g.vdata_cmp) {
        g.vdata_cmp[idx] += std::abs(rvalue) * vvalue;
    }
    if (g.vvec_cmp) {
        const long long nspat = 1LL * g.spat_size[0] * g.spat_size[1]
                * g.spat_size[2];
        for (int i = 0; i < 3; ++i)
            g.vvec_cmp[i * nspat + idx] += std::abs(rvalue) * vvec[i];
    }
    if (g.ddata_cmp) {
        g.ddata_cmp[idx] += std::abs(rvalue) * dvalue;
    }
    if (g.vdweight_cmp) {
        g.vdweight_cmp[idx] += std::abs(rvalue);
    }
}

// Write the fields of the voxel idx of a smooth volume (see
// FieldsArgs::fields): its light j (rvalue), velocity v and dispersion s
template<typename T> constexpr void
gmodel_volume_fields_write(
        int idx, T rvalue, T vvalue, T dvalue,
        const GridArgs<T>& g, const FieldsArgs<T>& f)
{
    const long long nspat = 1LL * g.spat_size[0] * g.spat_size[1]
            * g.spat_size[2];
    f.fields[idx] = rvalue;
    f.fields[nspat + idx] = vvalue;
    f.fields[2 * nspat + idx] = dvalue;
}

// Write the light of the voxel (x, y, z) of a smooth volume (rvalue), of
// the given velocity (also as a vector of the grid, vvec) and dispersion:
// dimmed by the opacity in front of it, to light, for its pixel of the
// image or its spectrum of the spectral cube (see LightAdd), to its maps
// and to its fields (see Output). Only this voxel writes to its maps and
// fields.
template<Output Out, typename T, typename LightT>
constexpr void
gmodel_volume_write(
        int x, int y, int z, T rvalue, T vvalue, const T* vvec, T dvalue,
        const GridArgs<T>& g, const FieldsArgs<T>& f, const LightT& light)
{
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
    light(x, y, rvalue, orvalue, vvalue, dvalue,
          dimmed ? &opacity : nullptr, g);
    const int idx = index_3d_to_1d(x, y, z, g.spat_size[0], g.spat_size[1]);
    gmodel_maps_write(idx, rvalue, orvalue, vvalue, vvec, dvalue, g);
    if constexpr (Out == Output::Fields)
        gmodel_volume_fields_write(idx, rvalue, vvalue, dvalue, g, f);
}

// Write the light of a layer, a component without a thickness (a thin disk
// or bar), on the line of sight of the spaxel (x, y): rvalue, with its
// velocity (also as a vector of the grid, vvec) and its dispersion, where
// the line crosses it, at the position pz along the depth axis (in voxels,
// see gmodel_depth_to_plane). It goes to light (see LightAdd), dimmed by the
// opacity in front of it, which is all that dims a layer, and to the maps
// of the voxel that holds it (a layer outside the grid has none).
template<Output Out, typename T, typename LightT>
constexpr void
gmodel_layer_write(
        int x, int y, T pz, T rvalue, T vvalue, const T* vvec, T dvalue,
        const GridArgs<T>& g, const LightT& light)
{
    constexpr bool dimmed = Out == Output::Dimmed;
    VoxelOpacity<T> opacity;
    if (dimmed)
        opacity = gmodel_layer_opacity(x, y, pz, g);
    const T orvalue = dimmed
            ? rvalue * gmodel_attenuation(
                    opacity, g.nopacity, g.opacity_ratios)
            : rvalue;
    light(x, y, rvalue, orvalue, vvalue, dvalue,
          dimmed ? &opacity : nullptr, g);

    // The position is checked while it is a float: converting one out of
    // the range of int, or NaN, is undefined
    const T vz = std::rint(pz);
    if (!(vz >= 0 && vz < g.spat_size[2]))
        return;
    gmodel_maps_write(
            index_3d_to_1d(x, y, int(vz), g.spat_size[0], g.spat_size[1]),
            rvalue, orvalue, vvalue, vvec, dvalue, g);
}

// Write the fields of a layer on the line of sight of the spaxel (x, y)
// (see FieldsArgs::fields): its light j (rvalue), its velocity v, its
// dispersion s and its position pz along the depth axis, wherever it is
// (even outside the grid)
template<typename T> constexpr void
gmodel_layer_fields_write(
        int x, int y, T rvalue, T vvalue, T dvalue, T pz,
        const GridArgs<T>& g, const FieldsArgs<T>& f)
{
    const long long nimage = 1LL * g.spat_size[0] * g.spat_size[1];
    const int idx = index_2d_to_1d(x, y, g.spat_size[0]);
    f.fields[idx] = rvalue;
    f.fields[nimage + idx] = vvalue;
    f.fields[2 * nimage + idx] = dvalue;
    f.fields[3 * nimage + idx] = pz;
}

// The coefficient of the line opacity of each line of a component a, a
// disk, a cone or a spheroid (see DiskArgs::opt: its traits a.opt, the
// row of the line of each in a.opt_rows, on its radial nodes a.rnodes),
// at the point (x, y) of its traits, of the radius r and the azimuth
// theta, in the ring rnidx, into coefficients (one for each line; there
// are at most TRAIT_NUM_MAX, one for each trait)
template<typename A, typename T> constexpr void
gmodel_line_opacity(
        T* coefficients, int rnidx, T x, T y, T r, T theta, const A& a,
        int nlines)
{
    for (int l = 0; l < nlines; ++l)
        coefficients[l] = 0;
    const T* cvalues = a.opt.cvalues;
    const T* pvalues = a.opt.pvalues;
    for (int i = 0; i < a.opt.n; ++i)
    {
        T value = 0;
        op_trait<T>(
                value, a.opt.uids[i], cvalues, pvalues, rnidx, a.rnodes,
                a.nrnodes, x, y, r, theta);
        if (a.opt_rows[i] >= 0)
            coefficients[a.opt_rows[i]] += value;
        cvalues += a.opt.ccounts[i];
        pvalues += a.opt.pcounts[i];
    }
}

// Add a point of a thick component a to the fields of line opacity of its
// voxel idx (see FieldsArgs::fields; they start at 0): its light rvalue
// times the coefficient of each line at the point (x, y, r, theta) of its
// traits, in the ring rnidx (see gmodel_line_opacity)
template<typename A, typename T> constexpr void
gmodel_line_opacity_fields_write(
        int idx, T rvalue, int rnidx, T x, T y, T r, T theta, const A& a,
        const GridArgs<T>& g, const FieldsArgs<T>& f)
{
    const long long nspat = 1LL * g.spat_size[0] * g.spat_size[1]
            * g.spat_size[2];
    T coefficients[TRAIT_NUM_MAX];
    gmodel_line_opacity(coefficients, rnidx, x, y, r, theta, a, g.nlines);
    for (int l = 0; l < g.nlines; ++l)
        f.fields[(3 + l) * nspat + idx] += rvalue * coefficients[l];
}

// The velocity that the moments of the clouds of a Monte Carlo disk are
// relative to (see gmodel_mcdisk_fields_moments): its systemic velocity
// at its first node (0 without one), so that the squares of the
// velocities are small (their differences lose less precision)
template<typename T> constexpr T
gmodel_fields_vref(const DiskArgs<T>& a)
{
    return a.vsys ? a.vsys[0] : T{0};
}

} // namespace gbkfit
