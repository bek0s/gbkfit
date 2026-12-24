#pragma once

#include <utility>

#include "gbkfit/constants.hpp"
#include "gbkfit/gmodel/cone.hpp"
#include "gbkfit/gmodel/disk.hpp"
#include "gbkfit/gmodel/spheroid.hpp"
#include "gbkfit/gmodel/traits.hpp"
#include "gbkfit/random.hpp"
#include "gbkfit/utilities/indexutils.hpp"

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
// the line (see gauss_1d_mass: precise far in its wings too). A line of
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
            edge_lo = gauss_1d_tail(
                    spec_zero + (cmin - T{0.5}) * spec_step, centre, sigma);
        }
    }

    // The light in the next channel
    constexpr T
    next()
    {
        if (nan)
            return T(NAN);
        const auto edge_hi = gauss_1d_tail(
                spec_zero + (c++ + T{0.5}) * spec_step, centre, sigma);
        const T value = flux * gauss_1d_mass(edge_lo, edge_hi) / spec_step;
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

// Whether every selection trait of the set spt keeps the point (x, y, r,
// theta) of the plane of a component, in the ring rnidx (a point is kept
// only if every trait selects it)
template<typename T> constexpr bool
gmodel_selected(
        const TraitSet<T>& spt,
        int rnidx, const T* rnodes, int nrnodes,
        T x, T y, T r, T theta)
{
    // (plain loops in the kernels, not traits_each: on a GPU, the locals
    // that a lambda captures by reference can go to local memory)
    const T* cvalues = spt.cvalues;
    const T* pvalues = spt.pvalues;
    for (int i = 0; i < spt.n; ++i)
    {
        T value = 0;
        sp_trait<T>(
                value, spt.uids[i], cvalues, pvalues, rnidx, rnodes, nrnodes,
                x, y, r, theta);
        if (!value)
            return false;
        cvalues += spt.ccounts[i];
        pvalues += spt.pcounts[i];
    }
    return true;
}

// The sum of the polar traits of the set pt at the point (x, y, r, theta)
// of the plane of a component, in the ring rnidx (e.g. the displacement
// of the vertical distortion traits)
template<auto PTraitFunT, typename T> constexpr T
gmodel_ptraits_sum(
        const TraitSet<T>& pt,
        int rnidx, const T* rnodes, int nrnodes,
        T x, T y, T r, T theta)
{
    const T* cvalues = pt.cvalues;
    const T* pvalues = pt.pvalues;
    T sum = 0;
    for (int i = 0; i < pt.n; ++i)
    {
        T value = 0;
        PTraitFunT(
                value, pt.uids[i], cvalues, pvalues, rnidx, rnodes, nrnodes,
                x, y, r, theta);
        sum += value;
        cvalues += pt.ccounts[i];
        pvalues += pt.pcounts[i];
    }
    return sum;
}

// Each polar trait of the set pt at the point (x, y, r, theta) of the
// plane of a component, in the ring rnidx, times its height trait of the
// set ht at the height |h| (or alone without height traits: a thin
// component), passed to visit(i, value) one at a time (no array of their
// values, see traits_each). project(i, value) transforms the value of
// polar trait i first (e.g. the speed of a velocity trait onto the line
// of sight; see vp_disk_project). Further arguments (hargs) go to the
// height traits, after the height (e.g. the half width of rh_trait_mean).
template<auto PTraitFunT, auto HTraitFunT, typename T, typename VisitT,
         typename ProjectT, typename ...HArgs>
constexpr void
gmodel_traits_each(
        VisitT visit, const TraitSet<T>& pt, const TraitSet<T>& ht,
        int rnidx, const T* rnodes, int nrnodes,
        T x, T y, T r, T theta, T h, ProjectT project, HArgs ...hargs)
{
    const T* pcvalues = pt.cvalues;
    const T* ppvalues = pt.pvalues;
    const T* hcvalues = ht.cvalues;
    const T* hpvalues = ht.pvalues;
    for (int i = 0; i < pt.n; ++i)
    {
        T value = 0;
        PTraitFunT(
                value, pt.uids[i], pcvalues, ppvalues, rnidx, rnodes, nrnodes,
                x, y, r, theta);
        value = project(i, value);
        if (ht.uids)
        {
            T hvalue = 0;
            HTraitFunT(
                    hvalue, ht.uids[i], hcvalues, hpvalues, rnidx, rnodes,
                    nrnodes, r, std::abs(h), hargs...);
            value *= hvalue;
            hcvalues += ht.ccounts[i];
            hpvalues += ht.pcounts[i];
        }
        visit(i, value);
        pcvalues += pt.ccounts[i];
        ppvalues += pt.pcounts[i];
    }
}

// The sum of the traits of gmodel_traits_each
template<auto PTraitFunT, auto HTraitFunT, typename T, typename ProjectT,
         typename ...HArgs>
constexpr T
gmodel_traits_sum(
        const TraitSet<T>& pt, const TraitSet<T>& ht,
        int rnidx, const T* rnodes, int nrnodes,
        T x, T y, T r, T theta, T h, ProjectT project, HArgs ...hargs)
{
    T sum = 0;
    gmodel_traits_each<PTraitFunT, HTraitFunT>(
            [&](int, T value) { sum += value; },
            pt, ht, rnidx, rnodes, nrnodes, x, y, r, theta, h, project,
            hargs...);
    return sum;
}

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
// vp_disk_project); with a pressure support, the tangential ones as one,
// corrected for it (see gmodel_disk_los_velocity_pressure), in the kernels
// of the full kinematics (see gmodel_disk_full_kinematics)
template<bool FullKinematics, typename T> constexpr T
gmodel_disk_los_velocity(
        const DiskArgs<T>& a, int rnidx,
        T x, T y, T r, T theta, T h, T z, T incl)
{
    if constexpr (FullKinematics) {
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

// Whether a disk takes the kernels of the full kinematics (their template
// parameter FullKinematics), which alone have the code of its rarer terms,
// so that the other kernels have none of its registers and local memory
// (on a GPU): its dispersion is anisotropic (its dispersion traits have
// directions, or the dispersion of its equilibrium is along z only, see
// gmodel_disk_dispersion), or its pressure support corrects its tangential
// traits (see gmodel_disk_los_velocity)
template<typename T> constexpr bool
gmodel_disk_full_kinematics(const DiskArgs<T>& a)
{
    return a.dpt_directions || a.deq_vertical || a.vpress;
}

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

// Call fn with the output of the kernel of a disk on a grid, with fields or
// not (see with_gmodel_output), whether it has the full kinematics (see
// gmodel_disk_full_kinematics), and whether it searches its rings (see
// gmodel_disk_ring_search), as its template arguments: for the drivers,
// which launch the kernel of those
template<typename T, typename F> void
with_disk_kernel(
        const DiskArgs<T>& a, const GridArgs<T>& g, const FieldsArgs<T>& f,
        F&& fn)
{
    with_gmodel_output(g, f, [&]<Output Out>() {
        const bool full = gmodel_disk_full_kinematics(a);
        const bool search = gmodel_disk_ring_search(a);
        if (full && search)
            fn.template operator()<Out, true, true>();
        else if (full)
            fn.template operator()<Out, true, false>();
        else if (search)
            fn.template operator()<Out, false, true>();
        else
            fn.template operator()<Out, false, false>();
    });
}

// The velocity dispersion of a disk on the line of sight at the point
// (x, y, r, theta) of its plane, in the ring rnidx, at the height h above
// it, seen at the inclination incl (radians): its dispersion traits (each
// polar trait times its height trait), positive, with the dispersion of
// its vertical equilibrium in quadrature. Isotropic, the absolute value of
// the sum of the traits. In the kernels of the full kinematics (see
// gmodel_disk_full_kinematics), the velocity ellipsoid (of an isotropic
// dispersion, the same): the dispersion along each direction (radial,
// tangential, vertical) is the absolute value of the sum of the isotropic
// traits and those along it, with the equilibrium along every direction
// or along z only (deq_vertical), and that on the line of sight is
// sqrt(s_tan^2 cos^2(theta) sin^2(incl) + s_rad^2 sin^2(theta) sin^2(incl)
// + s_ver^2 cos^2(incl)).
template<bool FullKinematics, typename T> constexpr T
gmodel_disk_dispersion(
        const DiskArgs<T>& a, int rnidx, T x, T y, T r, T theta, T h, T incl)
{
    // Ensure positive dispersion
    // Ideally, we want the caller to never use parameter values that result in
    // a negative dispersion. Unfortunately, this is hard to achieve.
    // Forcing a positive dispersion is a reasonable solution.
    if constexpr (!FullKinematics)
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
        return gmodel_ellipsoid_dispersion(srad, stan, sver, theta, incl);
    }
}

template<typename T> constexpr void
transform_cpos(T& x, T& y, T xpos, T ypos)
{
    x -= xpos;
    y -= ypos;
}

// Rotates by posa + 90 degrees (see transform_lh_rotate_z()), so that
// the position angle is measured from north (the y axis)
template<typename T> constexpr void
transform_posa(T& x, T& y, T posa)
{
    transform_lh_rotate_z(x, y, x, y, posa);
}

// Inverse of transform_posa(). Note that it is not transform_posa()
// with -posa, because transform_posa() is not a rotation by posa.
template<typename T> constexpr void
transform_posa_inverse(T& x, T& y, T posa)
{
    transform_lh_rotate_z(x, y, x, y, -posa - PI<T>);
}

template<typename T> constexpr void
transform_incl(T& y, T incl)
{
    y /= std::cos(incl);
}

template<typename T> constexpr void
transform_incl(T& y, T& z, T incl)
{
    transform_lh_rotate_x(y, z, y, z, incl);
}

template<typename T> constexpr void
transform_cpos_posa_incl(T& x, T& y, T xposi, T yposi, T posai, T incli)
{
    transform_cpos(x, y, xposi, yposi);
    transform_posa(x, y, posai);
    transform_incl(y, incli);
}

template<typename T> constexpr void
transform_cpos_posa_incl(T& x, T& y, T& z, T xposi, T yposi, T posai, T incli)
{
    transform_cpos(x, y, xposi, yposi);
    transform_posa(x, y, posai);
    transform_incl(y, z, incli);
}

// Inverse of transform_cpos_posa_incl(): from disk to sky coordinates
template<typename T> constexpr void
transform_cpos_posa_incl_inverse(
        T& x, T& y, T& z, T xposi, T yposi, T posai, T incli)
{
    transform_incl(y, z, -incli);
    transform_posa_inverse(x, y, posai);
    transform_cpos(x, y, -xposi, -yposi);
}

// A vector of the frame of a component at the position angle posa and the
// inclination incl (radians; see transform_cpos_posa_incl) as a vector of
// the grid g: along its x and y axes and the line of sight (see
// GridArgs::vvec_cmp)
template<typename T> constexpr void
gmodel_vector_to_grid(T* v, T posa, T incl, const GridArgs<T>& g)
{
    transform_incl(v[1], v[2], -incl);
    transform_posa_inverse(v[0], v[1], posa);
    transform_rh_rotate_z(
            v[0], v[1], v[0], v[1], -g.spat_rota * DEG_TO_RAD<T>);
}

// The radius of a point (x, y) of the sky in the plane of the node of the
// given index of a disk (transform_cpos_posa_incl), with the sines and
// cosines of its posa and incl (sin posa, cos posa, sin incl, cos incl of
// each node, see DiskArgs::posa_incl_sincos)
template<typename T> constexpr T
rnode_radius(
        T x, T y, bool loose, bool tilted, int index,
        const T* xpos, const T* ypos, const T* sincos)
{
    const T* sc = sincos + 4 * (tilted ? index : 0);
    x -= loose ? xpos[index] : xpos[0];
    y -= loose ? ypos[index] : ypos[0];
    // (transform_posa: transform_lh_rotate_z by posa; transform_incl)
    const T xr = - x * sc[0] + y * sc[1];
    const T yr = (- x * sc[1] - y * sc[0]) / sc[3];
    return std::sqrt(xr * xr + yr * yr);
}

// The radius of a point (x, y, z) in the frame of the node of the given
// index of a disk: its cylindrical radius (see the 2d rnode_radius)
template<typename T> constexpr T
rnode_radius(
        T x, T y, T z, bool loose, bool tilted, int index,
        const T* xpos, const T* ypos, const T* sincos)
{
    const T* sc = sincos + 4 * (tilted ? index : 0);
    x -= loose ? xpos[index] : xpos[0];
    y -= loose ? ypos[index] : ypos[0];
    // (transform_posa, then transform_incl: transform_lh_rotate_x by incl)
    const T xr = - x * sc[0] + y * sc[1];
    const T yr = (- x * sc[1] - y * sc[0]) * sc[3] + z * sc[2];
    return std::sqrt(xr * xr + yr * yr);
}

// The ring of a radius (not negative) of a component of the nodes (from
// 0): the index of the node that ends it, the last beyond the last node
// (a component does not end there, see nodewise and rp_trait_tail). A
// radius that is not a number (e.g. of parameters out of their range) is
// in the first ring: its light is NaN, so that it is seen.
template<typename T> constexpr int
ring_index(T radius, int nnodes, const T* nodes)
{
    // Linear search for the first node beyond the radius: the outer node
    // of its ring
    int index = 1;
    while (index < nnodes - 1 && radius >= nodes[index])
        ++index;
    return index;
}

// The radius of a point in the frame of the node of the given index of a
// disk: of a point (x, y) of the sky for a thin disk, (x, y, z) for a thick
// one (see the 2d and 3d rnode_radius)
template<typename T> constexpr T
rnode_radius(
        T x, T y, T z, bool thick, bool loose, bool tilted, int index,
        const T* xpos, const T* ypos, const T* sincos)
{
    return thick
            ? rnode_radius(x, y, z, loose, tilted, index, xpos, ypos, sincos)
            : rnode_radius(x, y, loose, tilted, index, xpos, ypos, sincos);
}

// The search of the rings of the nodes (from 0) of a loose or tilted disk
// that pass through a point (see ring_crossing): the first node to look
// at, the next, the radius beyond which no ring passes through the point,
// and of the node before the next, the point's radius in its frame and the
// node's radius less that.
template<typename T>
struct RingCrossings
{
    int first = 0;
    int next = 0;
    T reach = T(INFINITY);
    T radius = 0;
    T d = 0;
};

// Start the search of the rings of the nodes (from 0) of a loose or tilted
// disk that pass through a point (x, y) of the sky, or (x, y, z) of a
// thick disk, from bounds of its radius in the frame of each node (see
// rnode_radius) by its distance p from the centre of the first node, and
// the bounds of the disk (see DiskArgs::ring_bounds): the smallest |cos
// incl| of the nodes c, the largest distance of the centre of a node from
// that of the first s, and between two nodes in a row s1, the largest turn
// of the axis of the rings between two nodes in a row t1, and of a thick
// disk, the largest height of its light above the plane of a ring h0 and
// the largest change of the height of a point per unit of depth along the
// line of sight k (|area / volume|, see gmodel_disk_jacobian). A voxel
// takes the light of the heights half_depth k on either side of its
// centre (half_depth, the largest half extent of a voxel along the line of
// sight; see gmodel_smdisk_evaluate_ring): it has light within h = h0 +
// half_depth k of the plane of a ring.
//
// In the frame of a node, the radius of a point of a thin disk is between
// p - s and (p + s) / c (the sky stretches by up to 1 / c into the plane
// of a ring): the point is outside the rings of the nodes below the lower
// bound, and inside those of the nodes above the upper. That of a thick
// disk, a cylindrical radius, is at most p + s, and it is at least
// L = sqrt((p - s)^2 - h^2) where the point has light: no ring of light
// passes through it within the nodes below L - 2 m, m = s1 + (p + s) t1,
// the most that the radius of the point can change from one node to the
// next (so the radius of the point in the frame of a ring that passes
// through it between two nodes is within 2 m of the outer one).
template<typename T> constexpr RingCrossings<T>
ring_crossings_start(
        T x, T y, T z, bool thick, T half_depth, int nnodes, const T* nodes,
        const T* xpos, const T* ypos, const T* bounds)
{
    const T cos_min = bounds[0];
    const T shift = bounds[1];
    const T shift_step = bounds[2];
    const T turn_step = bounds[3];
    const T height = bounds[4] + half_depth * bounds[5];
    x -= xpos[0];
    y -= ypos[0];
    const T p = std::sqrt(x * x + y * y + (thick ? z * z : T(0)));
    RingCrossings<T> s;
    s.reach = thick ? p + shift : (p + shift) / cos_min;
    T lower = p - shift;
    if (thick)
    {
        const T near = std::max(lower, T(0));
        const T margin = shift_step + (p + shift) * turn_step;
        lower = std::sqrt(std::max(near * near - height * height, T(0)))
                - 2 * margin;
    }
    // Binary search for the last node below the lower bound
    int lo = 0, hi = nnodes;
    while (lo < hi)
    {
        const int mid = (lo + hi) / 2;
        if (nodes[mid] < lower)
            lo = mid + 1;
        else
            hi = mid;
    }
    s.first = s.next = lo > 0 ? lo - 1 : 0;
    return s;
}

// The next ring of the nodes (from 0) of a loose or tilted disk that passes
// through a point (x, y) of the sky, or (x, y, z) of a thick disk, in the
// search s (see ring_crossings_start): false when there are no more, else
// true, with the index of the node that ends the ring (see ring_index) and
// the radius of the point in it. The point is within the ring of a node
// where its radius in the node's frame (see rnode_radius) is below the
// node's, and the rings between two nodes pass through it where that
// changes, at the radius where the difference, linear between the two
// nodes, is 0 (the strategy of velfi). A disk whose rings do not overlap on
// the sky passes through a point once; where a warp makes its rings overlap
// (or fold), a line of sight crosses several, and each adds its light.
// Beyond the last node the point is in the tail of the last ring, in its
// plane (a component keeps its geometry there, see nodewise), if its radius
// there is beyond the node. A radius that is not a number (e.g. of
// parameters out of their range) is in the first ring, alone: its light is
// NaN, so that it is seen.
template<typename T> constexpr bool
ring_crossing(
        RingCrossings<T>& s, int& index, T& radius,
        T x, T y, T z, bool thick, bool loose, bool tilted,
        int nnodes, const T* nodes,
        const T* xpos, const T* ypos, const T* sincos)
{
    while (s.next <= nnodes)
    {
        const int k = s.next++;
        // After the last node: its tail
        if (k == nnodes)
        {
            index = nnodes - 1;
            radius = s.radius;
            return !(s.d > 0);
        }
        const T r = rnode_radius(
                x, y, z, thick, loose, tilted, k, xpos, ypos, sincos);
        const T d = nodes[k] - r;
        if (std::isnan(d))
        {
            s.next = nnodes + 1;
            index = 1;
            radius = d;
            return true;
        }
        const T d_prev = s.d;
        s.radius = r;
        s.d = d;
        // Beyond the reach of the rings, the point is inside each: no
        // other passes through it
        if (d > 0 && nodes[k] > s.reach)
            s.next = nnodes + 1;
        if (k > s.first && (d_prev > 0) != (d > 0))
        {
            index = k;
            radius = (nodes[k] * d_prev - nodes[k - 1] * d) / (d_prev - d);
            return true;
        }
    }
    return false;
}

// The number of planes of line opacity in the fields of a thick
// component a, a thick disk, a cone or a spheroid (see FieldsArgs::fields):
// one for each line with line opacity (traits a.opt), none without
template<typename A, typename T> constexpr int
gmodel_fields_lines(const A& a, const GridArgs<T>& g)
{
    return a.opt.uids ? g.nlines : 0;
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
// gmodel_disk_full_kinematics), and its velocity as a vector, if wanted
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
    const bool full = gmodel_disk_full_kinematics(a);
    c.vvalue = full
            ? gmodel_disk_los_velocity<true>(
                    a, rnidx, xd, yd, rd, theta, height, height, incli)
            : gmodel_disk_los_velocity<false>(
                    a, rnidx, xd, yd, rd, theta, height, height, incli);

    // Apply systemic velocity
    c.vvalue += vsysi;

    // The velocity as a vector of the grid (if wanted)
    if (g.vvec_cmp) {
        gmodel_disk_velocity(
                c.vvec, a.vpt, a.vht, a.vpt_directions, rnidx, a.rnodes,
                a.nrnodes, xd, yd, rd, theta, height, height, incli,
                a.vpress);
        gmodel_vector_to_grid(c.vvec, posai, incli, g);
    }

    // Dispersion traits, and the dispersion of the vertical equilibrium,
    // on the line of sight
    c.dvalue = full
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
// sky, at the point of its midplane at the radius rn of the ring of the
// node rnidx and the position (xn, yn) of the plane of the ring (at the
// position angle posai and the inclination incli, radians; see
// transform_cpos_posa_incl), where its vertical distortions displace the
// midplane by zeta, of the derivatives dzeta_r and dzeta_theta (see
// gmodel_disk_displacement). In the frame of the ring, where the line of
// sight is n = (0, sin i, cos i), the derivatives of the map are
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
// there, area the area of the sky that a unit of area of its midplane
// covers, and area / volume the change of the height h per unit of depth
// along the line of sight: 1, cos i and cos i for a flat disk. (Off the
// midplane, the turns change them in proportion to the height.) area is 0
// where the rings fold on the sky (at the edge of a region where they
// overlap, see ring_crossing): the light of a thin disk is unbounded
// there, though its integral is not, and a pixel takes it at its centre.
// The terms of c' and w are only in the kernels of the disks whose rings
// turn or move, RingSearch (see gmodel_disk_ring_search), so that the
// kernels of the other disks have none of their registers; a disk whose
// rings stay and whose midplane is not displaced is a plane, of cos i
// and 1 everywhere.
template<bool RingSearch, typename T> constexpr DiskJacobian<T>
gmodel_disk_jacobian(
        const DiskArgs<T>& a, int rnidx, T rn, T xn, T yn, T posai, T incli,
        T zeta, T dzeta_r, T dzeta_theta)
{
    const T sin_incl = std::sin(incli), cos_incl = std::cos(incli);
    DiskJacobian<T> j;
    j.area = cos_incl;
    j.volume = 1;
    if (!RingSearch && !a.zpt.uids)
        return j;
    const T rho = std::sqrt(xn * xn + yn * yn);
    const T cos_theta = rho > 0 ? xn / rho : T(1);
    const T sin_theta = rho > 0 ? yn / rho : T(0);
    // (d/dr of rings that stay)
    T drx = cos_theta, drz = dzeta_r;
    if constexpr (RingSearch)
    {
        T dposa, dincl, cx, cy, cz = 0;
        gmodel_disk_geometry_slopes(a, rnidx, rn, dposa, dincl, cx, cy);
        // (c', a vector, turned into the frame of the ring as its points
        // are)
        if (a.loose)
        {
            transform_posa(cx, cy, posai);
            transform_incl(cy, cz, incli);
        }
        drx += cx + dposa * (zeta * sin_incl - rn * cos_incl * sin_theta);
        drz += cz + rn * (dincl * sin_theta - dposa * sin_incl * cos_theta);
        j.volume += cx * cos_theta + cy * sin_theta
                + zeta * (dposa * sin_incl * cos_theta - dincl * sin_theta);
    }
    j.area = cos_incl * j.volume - sin_incl * (
            drz * sin_theta + (rn > 0 ? drx * dzeta_theta / rn : T(0)));
    return j;
}

// The number of evaluations of a smooth disk along each spaxel: one for
// each voxel of a thick disk, and one for a thin disk (see
// gmodel_smdisk_evaluate_spaxel)
template<typename T> constexpr int
gmodel_smdisk_size_z(const DiskArgs<T>& a, const GridArgs<T>& g)
{
    return a.rht.uids ? g.spat_size[2] : 1;
}

// The fields of a voxel of a thick smooth disk, or of the layer of a thin
// one, from the rings that cross it (see ring_crossings and
// FieldsArgs::fields): the sum of their light j, and of their absolute
// light w, times dv and dv^2 + s^2 (dv their velocity relative to that of
// the first, s their dispersion) and times their position along the depth
// axis pz. Several rings make one line of the same light and the same mean
// and variance of velocity, at their mean position (as the clouds of a
// voxel of a Monte Carlo disk do, see gmodel_mcdisk_fields_moments); one
// ring keeps its own.
template<typename T>
struct SmdiskFields
{
    int n = 0;
    T j = 0, w = 0, wdv = 0, wdv2 = 0, wpz = 0;
    // The velocity, dispersion and position of the first ring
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

    // The velocity, dispersion and position of the line of the rings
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

// Evaluate the ring of the node rnidx of a smooth disk at the radius rn
// that passes through the voxel (x, y, z) of a thick disk, or the line of
// sight of the spaxel (x, y) of a thin one (z = 0), at (xn, yn, zn) of the
// sky (see SmdiskVoxel); rnidx -1 for a disk that is not loose or tilted,
// whose one ring there follows from its plane. It gives its light to
// light (see LightAdd), writes its other outputs, and adds its fields to
// fields (see SmdiskFields). FullKinematics and RingSearch: those of the
// kernel (see SmdiskVoxel).
template<Output Out, bool FullKinematics, bool RingSearch, typename T,
         typename LightT>
constexpr void
gmodel_smdisk_evaluate_ring(
        int x, int y, int z, T xn, T yn, T zn, int rnidx, T rn,
        const DiskArgs<T>& a, const GridArgs<T>& g, const FieldsArgs<T>& f,
        SmdiskFields<T>& fields, const LightT& light)
{
    const bool is_thin = a.rht.uids == nullptr;
    const bool has_depth = g.spat_step[2] != 0;

    // Calculate systemic velocity and geometrical parameters
    const T vsysi = !a.vsys ? 0
            : a.loose ? nodewise(rn, rnidx, a.rnodes, a.vsys) : a.vsys[0];
    const T xposi = a.loose
            ? nodewise(rn, rnidx, a.rnodes, a.xpos) : a.xpos[0];
    const T yposi = a.loose
            ? nodewise(rn, rnidx, a.rnodes, a.ypos) : a.ypos[0];
    T posai = a.tilted ? nodewise(rn, rnidx, a.rnodes, a.posa) : a.posa[0];
    T incli = a.tilted ? nodewise(rn, rnidx, a.rnodes, a.incl) : a.incl[0];
    posai *= DEG_TO_RAD<T>;
    incli *= DEG_TO_RAD<T>;

    // world-to-disk transform
    if (is_thin) {
        transform_cpos_posa_incl(xn, yn, xposi, yposi, posai, incli);
    } else {
        transform_cpos_posa_incl(xn, yn, zn, xposi, yposi, posai, incli);
    }

    // The position along the depth axis (in voxels) of the light: that of
    // the voxel, or for a thin disk that of the crossing of its plane, at
    // the depth yn * sin(incl)
    T pz = z;
    if (is_thin && has_depth) {
        pz = (yn * std::sin(incli) - g.spat_zero[2]) / g.spat_step[2];
    }

    // The radius and the ring of a disk that is not loose or tilted
    if constexpr (!RingSearch) {
        rn = std::sqrt(xn * xn + yn * yn);
        rnidx = ring_index(rn, a.nrnodes, a.rnodes);
    }
    const T theta = std::atan2(yn, xn);

    // Selection traits
    if (!gmodel_selected(a.spt, rnidx, a.rnodes, a.nrnodes, xn, yn, rn, theta))
        return;

    // Vertical distortion traits (of a thick disk), and the slopes of the
    // displacement (see gmodel_disk_displacement)
    T zvalue = 0, zvalue_dr = 0, zvalue_dtheta = 0;
    if (a.zpt.uids)
    {
        zvalue = gmodel_disk_displacement(
                a, rnidx, rn, theta, zvalue_dr, zvalue_dtheta);

        // The distortion displaces the midplane: the height of the voxel
        // above it (as the Monte Carlo disk places its clouds)
        zn -= zvalue;
    }

    // The Jacobian of the disk at the point of its midplane: of the slant
    // of the disk, which its warps change (see gmodel_disk_jacobian)
    const DiskJacobian<T> jacobian = gmodel_disk_jacobian<RingSearch>(
            a, rnidx, rn, xn, yn, posai, incli,
            zvalue, zvalue_dr, zvalue_dtheta);

    // Density traits: of a thick disk, the mean of their height traits
    // over the heights that the voxel spans along the line of sight, so
    // that a layer thinner than a voxel keeps its light (see
    // rh_trait_mean): on either side of its centre, half its depth times
    // the change of the height per unit of depth, area / volume. That is
    // |cos incl| for a flat disk, and more or less than that where the
    // rings of a warp turn or move with the radius, or its midplane
    // slopes: each height along the line of sight is then still in one
    // voxel, so that the layer is counted once
    const T half_depth = is_thin ? T(0) : std::abs(
            g.spat_step[2] * jacobian.area / jacobian.volume) / 2;
    T rvalue = gmodel_traits_sum<rp_trait<T>, rh_trait_mean<T>>(
            a.rpt, a.rht, rnidx, a.rnodes, a.nrnodes,
            xn, yn, rn, theta, zn, Unprojected{}, half_depth);

    // Discard pixels with zero density
    if (!rvalue) {
        return;
    }

    // A thin disk is seen at a slant: its light is its surface density
    // over the area of the sky that a unit of its area covers, that is
    // |cos incl| for a flat disk (seen from either side: above 90 degrees,
    // and at 90 in float, the cosine is negative), and more or less than
    // that for a tilted or loose one, whose rings change their geometry
    // with the radius
    if (is_thin) {
        rvalue /= std::abs(jacobian.area);
    }

    // A thick disk is integrated along the line of sight: the light of the
    // voxel is its density times its volume as a volume of the disk, its
    // own over the volume of the sky that a unit of volume of the disk
    // takes there: 1 for a flat disk or a tilted one whose midplane stays,
    // and more or less than that for a loose one, or one whose rings turn
    // where its midplane is displaced
    if (!is_thin) {
        rvalue *= g.spat_step[2];
        rvalue /= std::abs(jacobian.volume);
    }

    // Velocity traits: their speeds, projected on the line of sight
    // (a thin disk is in its plane: zn is not a height)
    T vvalue = gmodel_disk_los_velocity<FullKinematics>(
            a, rnidx, xn, yn, rn, theta, zn, is_thin ? T(0) : zn, incli);

    // Apply systemic velocity
    vvalue += vsysi;

    // The velocity as a vector of the grid (if wanted)
    T vvec[3] = {0, 0, 0};
    if (g.vvec_cmp) {
        gmodel_disk_velocity(
                vvec, a.vpt, a.vht, a.vpt_directions, rnidx, a.rnodes,
                a.nrnodes, xn, yn, rn, theta, zn, is_thin ? T(0) : zn,
                incli, FullKinematics ? a.vpress : nullptr);
        gmodel_vector_to_grid(vvec, posai, incli, g);
    }

    // Dispersion traits, and the dispersion of the vertical equilibrium,
    // on the line of sight
    const T dvalue = gmodel_disk_dispersion<FullKinematics>(
            a, rnidx, xn, yn, rn, theta, zn, incli);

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
                idx, rvalue, rnidx, xn, yn, rn, theta, a, g, f);
    }
}

// The evaluation of the voxel (x, y, z) of a thick smooth disk, or of the
// spaxel (x, y) of a thin one (z = 0), one ring at a time: each ring that
// passes through it (see gmodel_smdisk_evaluate_ring), the one there of a
// disk that is not loose or tilted, and of one that is, those of
// ring_crossing (several where the rings of a warp overlap on the sky).
// On a grid with a depth axis, the light of a thin disk is in the voxel
// where its plane crosses the line of sight of the spaxel (none if that is
// outside the grid, though its light still reaches the image or spectral
// cube), dimmed by the opacity in front of the crossing. The light of each
// ring of the voxel goes to the pixel and the spectrum of its spaxel,
// which the other voxels of the spaxel add to too: one thread adds them in
// turn, or a warp keeps them to add up in order (see LightAdd). Only this
// voxel writes to its other outputs. Out is what it writes (see Output),
// FullKinematics whether it has the rarer terms of the kinematics (see
// gmodel_disk_full_kinematics), and RingSearch whether it searches the
// rings of a loose or tilted disk (see gmodel_disk_ring_search).
template<Output Out, bool FullKinematics, bool RingSearch, typename T>
struct SmdiskVoxel
{
    const DiskArgs<T>& a;
    const GridArgs<T>& g;
    const FieldsArgs<T>& f;
    int x, y, z;
    // The voxel on the sky, the search of its rings (see RingCrossings,
    // with RingSearch), and their fields (see SmdiskFields)
    T xn, yn, zn;
    RingCrossings<T> search;
    SmdiskFields<T> fields;

    constexpr
    SmdiskVoxel(
            int x, int y, int z, const DiskArgs<T>& a, const GridArgs<T>& g,
            const FieldsArgs<T>& f)
        : a(a), g(g), f(f), x(x), y(y), z(z)
    {
        // image-to-world transform
        xn = g.spat_zero[0] + x * g.spat_step[0];
        yn = g.spat_zero[1] + y * g.spat_step[1];
        zn = g.spat_zero[2] + (z + g.slab_zero) * g.spat_step[2];
        transform_rh_rotate_z(xn, yn, xn, yn, g.spat_rota * DEG_TO_RAD<T>);
        if constexpr (RingSearch)
        {
            search = ring_crossings_start(
                    xn, yn, zn, !thin(), std::abs(g.spat_step[2]) / 2,
                    a.nrnodes, a.rnodes, a.xpos, a.ypos, a.ring_bounds);
        }
    }

    constexpr bool
    thin() const
    {
        return a.rht.uids == nullptr;
    }

    // Evaluate the next ring of the voxel, if any, with light, which
    // takes its light (see LightAdd); whether there may be more (the one
    // ring of a disk that is not loose or tilted is the last)
    template<typename LightT> constexpr bool
    next(const LightT& light)
    {
        if constexpr (RingSearch)
        {
            int rnidx = 0;
            T rn = 0;
            if (!ring_crossing(
                    search, rnidx, rn, xn, yn, zn, !thin(), a.loose,
                    a.tilted, a.nrnodes, a.rnodes, a.xpos, a.ypos,
                    a.posa_incl_sincos))
                return false;
            gmodel_smdisk_evaluate_ring<Out, FullKinematics, RingSearch>(
                    x, y, z, xn, yn, zn, rnidx, rn, a, g, f, fields, light);
            return true;
        }
        else
        {
            gmodel_smdisk_evaluate_ring<Out, FullKinematics, RingSearch>(
                    x, y, z, xn, yn, zn, -1, T(0), a, g, f, fields, light);
            return false;
        }
    }

    // Write the fields of the voxel, once its rings are evaluated: of the
    // layer of a thin disk, wherever its plane crosses the line of sight
    // (even outside the grid), or of the voxel of a thick one; of its
    // rings, one line (see SmdiskFields)
    constexpr void
    finish() const
    {
        if (!(Out == Output::Fields && fields.n > 0))
            return;
        T vvalue = 0, dvalue = 0, pz = 0;
        fields.line(vvalue, dvalue, pz);
        if (thin())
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
template<Output Out, bool FullKinematics, bool RingSearch, typename T,
         typename LightT>
constexpr void
gmodel_smdisk_evaluate_spaxel(
        int x, int y, int z, const DiskArgs<T>& a, const GridArgs<T>& g,
        const FieldsArgs<T>& f, const LightT& light)
{
    SmdiskVoxel<Out, FullKinematics, RingSearch, T> voxel(x, y, z, a, g, f);
    while (voxel.next(light)) {}
    voxel.finish();
}

// Evaluate the voxel (x, y, z) of a smooth cone. A point of its frame (see
// ConeArgs) is in the shell of its distance r from the apex, at the
// azimuth theta around the axis and on the side of the sign of z, and its
// height traits are at its distance from the mid-surface of the walls, d
// = R cos(wall) - |z| sin(wall) (R the distance from the axis; on a disk,
// wall = 90 degrees, |d| = |z|). light takes the light of the voxel for
// the pixel and the spectrum of its spaxel (see LightAdd), which the
// other voxels of the spaxel add to too: one thread adds them in turn, or
// a warp keeps them to add up in order. Only this voxel writes to its
// other outputs. Out is what it writes (see Output; its line opacity, if
// a.opt has traits, of its shells, as its density traits).
template<Output Out, typename T, typename LightT>
constexpr void
gmodel_smcone_evaluate_voxel(
        int x, int y, int z, const ConeArgs<T>& a, const GridArgs<T>& g,
        const FieldsArgs<T>& f, const LightT& light)
{
    // image-to-world transform
    T xn = g.spat_zero[0] + x * g.spat_step[0];
    T yn = g.spat_zero[1] + y * g.spat_step[1];
    T zn = g.spat_zero[2] + (z + g.slab_zero) * g.spat_step[2];
    transform_rh_rotate_z(xn, yn, xn, yn, g.spat_rota * DEG_TO_RAD<T>);

    // world-to-cone transform
    const T incli = a.incl[0] * DEG_TO_RAD<T>;
    transform_cpos_posa_incl(
            xn, yn, zn, a.xpos[0], a.ypos[0], a.posa[0] * DEG_TO_RAD<T>,
            incli);

    // The side, the shell, the azimuth and the distance from the
    // mid-surface of the walls
    if (!((zn >= 0 && a.positive) || (zn <= 0 && a.negative)))
        return;
    const T rn = std::sqrt(xn * xn + yn * yn + zn * zn);
    const int rnidx = ring_index(rn, a.nrnodes, a.rnodes);
    const T theta = std::atan2(yn, xn);
    const T wall = a.wall[0] * DEG_TO_RAD<T>;
    const T dn = std::sqrt(xn * xn + yn * yn) * std::cos(wall)
            - std::abs(zn) * std::sin(wall);

    // Selection traits
    if (!gmodel_selected(a.spt, rnidx, a.rnodes, a.nrnodes, xn, yn, rn, theta))
        return;

    // Density traits, integrated along the spatial z axis
    T rvalue = gmodel_traits_sum<rp_trait<T>, rh_trait<T>>(
            a.rpt, a.rht, rnidx, a.rnodes, a.nrnodes,
            xn, yn, rn, theta, dn, Unprojected{});
    if (!rvalue)
        return;
    rvalue *= g.spat_step[2];

    // Velocity traits: their speeds, projected on the line of sight, and
    // the systemic velocity
    T vvalue = gmodel_traits_sum<vp_trait<T>, vh_trait<T>>(
            a.vpt, a.vht, rnidx, a.rnodes, a.nrnodes,
            xn, yn, rn, theta, dn,
            [&](int i, T value) {
                return vp_cone_project(
                        value, a.vpt_directions[i], xn, yn, zn, rn, incli);
            });
    vvalue += a.vsys ? a.vsys[0] : 0;

    // The velocity as a vector of the grid (if wanted)
    T vvec[3] = {0, 0, 0};
    if (g.vvec_cmp) {
        gmodel_cone_velocity(vvec, a, rnidx, xn, yn, zn, rn, theta, dn);
        gmodel_vector_to_grid(vvec, a.posa[0] * DEG_TO_RAD<T>, incli, g);
    }

    // Dispersion traits (positive, as that of a disk)
    const T dvalue = std::abs(gmodel_traits_sum<dp_trait<T>, dh_trait<T>>(
            a.dpt, a.dht, rnidx, a.rnodes, a.nrnodes,
            xn, yn, rn, theta, dn, Unprojected{}));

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

    const int idx = index_3d_to_1d(x, y, z, g.spat_size[0], g.spat_size[1]);
    gmodel_maps_write(idx, rvalue, orvalue, vvalue, vvec, dvalue, g);
    if constexpr (Out == Output::Fields) {
        gmodel_volume_fields_write(idx, rvalue, vvalue, dvalue, g, f);
        if (a.opt.uids) {
            gmodel_line_opacity_fields_write(
                    idx, rvalue, rnidx, xn, yn, rn, theta, a, g, f);
        }
    }
}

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
    // image-to-world transform
    xn = g.spat_zero[0] + x * g.spat_step[0];
    yn = g.spat_zero[1] + y * g.spat_step[1];
    zn = g.spat_zero[2] + (z + g.slab_zero) * g.spat_step[2];
    transform_rh_rotate_z(xn, yn, xn, yn, g.spat_rota * DEG_TO_RAD<T>);

    // world-to-spheroid transform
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
    // image-to-world transform
    xn = g.spat_zero[0] + x * g.spat_step[0];
    yn = g.spat_zero[1] + y * g.spat_step[1];
    transform_rh_rotate_z(xn, yn, xn, yn, g.spat_rota * DEG_TO_RAD<T>);

    // world-to-projection transform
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

// Whether the stars of a spheroid move: it has kinematics, of the Jeans
// tables or of traits (see SpheroidArgs::jeans and SpheroidArgs::vpt)
template<typename T> constexpr bool
gmodel_spheroid_moves(const SpheroidArgs<T>& a)
{
    return a.jeans || a.vpt.uids;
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
// of its frame, if wanted (vector)
template<typename T> constexpr void
gmodel_spheroid_traits_kinematics(
        T x, T y, T z, T R, T theta, T incl, const SpheroidArgs<T>& a,
        T& velocity, T& dispersion, T* vector)
{
    const int rnidx = ring_index(R, a.nrnodes, a.rnodes);
    if (vector)
        gmodel_disk_velocity(
                vector, a.vpt, a.vht, a.vpt_directions, rnidx, a.rnodes,
                a.nrnodes, x, y, R, theta, z, z, incl);

    // Velocity traits: their speeds, projected on the line of sight, and
    // the systemic velocity
    velocity = a.vsys[0] + gmodel_traits_sum<vp_trait<T>, vh_trait<T>>(
            a.vpt, a.vht, rnidx, a.rnodes, a.nrnodes,
            x, y, R, theta, z,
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
            r * std::cos(theta), r * std::sin(theta), r, theta, T{0},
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
template<typename T> constexpr void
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
        gmodel_spheroid_traits_kinematics(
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
// as its dispersion traits; at the centre of the voxel).
template<Output Out, typename T, typename LightT>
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
                gmodel_spheroid_kinematics(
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
            gmodel_spheroid_kinematics(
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

// The polar traits of the set of a DiskTraitsArgs at its point j, in the
// ring rnidx, passed to visit(i, value) one at a time (see traits_each):
// at its planar coordinates r xy_scale (cos theta, sin theta)
template<auto PTraitFunT, typename T, typename VisitT> constexpr void
gmodel_disk_ptraits_point(
        VisitT visit, int j, int rnidx, const DiskTraitsArgs<T>& a)
{
    const TraitSet<T>& t = a.traits;
    const T r = a.r[j];
    const T theta = a.theta[j] * DEG_TO_RAD<T>;
    const T planar = r * a.xy_scale;
    traits_each<PTraitFunT>(
            visit, t.n, t.uids, t.cvalues, t.ccounts, t.pvalues, t.pcounts,
            rnidx, a.rnodes, a.nrnodes,
            planar * std::cos(theta), planar * std::sin(theta), r, theta);
}

// The height traits of the set of a DiskTraitsArgs at its point j, in the
// ring rnidx, passed to visit(i, value) one at a time: at |z|, as the
// disk kernels evaluate them
template<auto HTraitFunT, typename T, typename VisitT> constexpr void
gmodel_disk_htraits_point(
        VisitT visit, int j, int rnidx, const DiskTraitsArgs<T>& a)
{
    const TraitSet<T>& t = a.traits;
    traits_each<HTraitFunT>(
            visit, t.n, t.uids, t.cvalues, t.ccounts, t.pvalues, t.pcounts,
            rnidx, a.rnodes, a.nrnodes, a.r[j], std::abs(a.z[j]));
}

// Evaluate each trait of the set of a DiskTraitsArgs at its point j, as
// the disk kernels do: in the ring of the radius of the point, with the
// node-wise parameters interpolated linearly between the (sub)nodes. The
// values are those of the traits before the kernels combine them (e.g.
// a velocity trait projected, if asked, without the systemic velocity;
// a dispersion trait without the equilibrium of the disk); beyond the
// last node, with the tails of the density traits (see rp_trait_tail)
// and the node-wise values of the last node (see nodewise).
template<typename T> constexpr void
gmodel_disk_traits_point(int j, const DiskTraitsArgs<T>& a)
{
    // (the value of trait i goes to row i of the output)
    auto write = [&](int i, T value) { a.out[i * a.npoints + j] = value; };
    const int rnidx = ring_index(a.r[j], a.nrnodes, a.rnodes);
    switch (a.kind)
    {
    case TraitKind::RPT:
        gmodel_disk_ptraits_point<rp_trait<T>>(write, j, rnidx, a);
        break;
    case TraitKind::VPT:
        if (a.project) {
            // (polar traits, in the plane of the disk: z = 0)
            const T theta = a.theta[j] * DEG_TO_RAD<T>;
            const T incl = a.incl * DEG_TO_RAD<T>;
            gmodel_disk_ptraits_point<vp_trait<T>>(
                    [&](int i, T value) {
                        write(i, vp_disk_project(
                                value, a.directions[i], a.r[j], theta, T(0),
                                incl));
                    },
                    j, rnidx, a);
        } else {
            gmodel_disk_ptraits_point<vp_trait<T>>(write, j, rnidx, a);
        }
        break;
    case TraitKind::DPT:
        gmodel_disk_ptraits_point<dp_trait<T>>(write, j, rnidx, a);
        break;
    case TraitKind::ZPT:
        gmodel_disk_ptraits_point<zp_trait<T>>(write, j, rnidx, a);
        break;
    case TraitKind::SPT:
        gmodel_disk_ptraits_point<sp_trait<T>>(write, j, rnidx, a);
        break;
    case TraitKind::OPT:
        gmodel_disk_ptraits_point<op_trait<T>>(write, j, rnidx, a);
        break;
    case TraitKind::RHT:
        gmodel_disk_htraits_point<rh_trait<T>>(write, j, rnidx, a);
        break;
    case TraitKind::VHT:
        gmodel_disk_htraits_point<vh_trait<T>>(write, j, rnidx, a);
        break;
    case TraitKind::DHT:
        gmodel_disk_htraits_point<dh_trait<T>>(write, j, rnidx, a);
        break;
    }
}

} // namespace gbkfit
