#pragma once

// The polar traits: a density over the plane

#include <algorithm>
#include <cassert>
#include <cmath>

#include "core/constants.hpp"
#include "core/math/basics.hpp"
#include "core/math/distributions.hpp"
#include "core/traits/nodes.hpp"
#include "core/traits/uids.hpp"

namespace gbkfit {

template<typename T> constexpr void
p_trait_uniform(T& out, const T* params)
{
    out = params[0];
}

template<typename T> constexpr void
p_trait_exponential(T& out, T r, const T* params)
{
    T a = params[0];
    T s = params[1];
    out = exponential_1d_fun<T>(r, a, 0, s);
}

template<typename T> constexpr void
p_trait_gauss(T& out, T r, const T* params)
{
    T a = params[0];
    T s = params[1];
    out = gauss_1d_fun<T>(r, a, 0, s);
}

template<typename T> constexpr void
p_trait_ggauss(T& out, T r, const T* params)
{
    T a = params[0];
    T s = params[1];
    T b = params[2];
    out = ggauss_1d_fun<T>(r, a, 0, s, b);
}

template<typename T> constexpr void
p_trait_lorentz(T& out, T r, const T* params)
{
    T a = params[0];
    T s = params[1];
    out = lorentz_1d_fun<T>(r, a, 0, s);
}

template<typename T> constexpr void
p_trait_moffat(T& out, T r, const T* params)
{
    T a = params[0];
    T s = params[1];
    T b = params[2];
    out = moffat_1d_fun<T>(r, a, 0, s, b);
}

template<typename T> constexpr void
p_trait_sech2(T& out, T r, const T* params)
{
    T a = params[0];
    T s = params[1];
    out = sech2_1d_fun<T>(r, a, 0, s);
}

template<auto FUN, typename T> constexpr void
p_trait_mixture_1p(T& out, T r, T theta, const T* consts, const T* params)
{
    T res = 0;
    int nblobs = std::rint(consts[0]);
    for(int i = 0; i < nblobs; ++i)
    {
        T blob_r = params[         i];  // polar coord (radius)
        T blob_t = params[1*nblobs+i];  // polar coord (angle)
        T blob_a = params[2*nblobs+i];  // amplitude
        T blob_s = params[3*nblobs+i];  // scale
        T blob_q = params[4*nblobs+i];  // axis ratio
        T blob_p = params[5*nblobs+i];  // blob roll (relative to blob_t)
        blob_t *= DEG_TO_RAD<T>;
        blob_p *= DEG_TO_RAD<T>;
        T xn = r * std::cos(theta) - blob_r * std::cos(blob_t);
        T yn = r * std::sin(theta) - blob_r * std::sin(blob_t);
        transform_lh_rotate_z(xn, yn, xn, yn, blob_t + blob_p);
        T rn = std::sqrt(xn * xn + (yn * yn) / (blob_q * blob_q));
        res += FUN(rn, blob_a, 0, blob_s);
    }
    out = res;
}

template<auto FUN, typename T> constexpr void
p_trait_mixture_2p(T& out, T r, T theta, const T* consts, const T* params)
{
    T res = 0;
    int nblobs = std::rint(consts[0]);
    for(int i = 0; i < nblobs; ++i)
    {
        T blob_r = params[         i];  // polar coord (radius)
        T blob_t = params[1*nblobs+i];  // polar coord (angle)
        T blob_a = params[2*nblobs+i];  // amplitude
        T blob_s = params[3*nblobs+i];  // scale
        T blob_b = params[4*nblobs+i];  // shape
        T blob_q = params[5*nblobs+i];  // axis ratio
        T blob_p = params[6*nblobs+i];  // blob roll (relative to blob_t)
        blob_t *= DEG_TO_RAD<T>;
        blob_p *= DEG_TO_RAD<T>;
        T xn = r * std::cos(theta) - blob_r * std::cos(blob_t);
        T yn = r * std::sin(theta) - blob_r * std::sin(blob_t);
        transform_lh_rotate_z(xn, yn, xn, yn, blob_t + blob_p);
        T rn = std::sqrt(xn * xn + (yn * yn) / (blob_q * blob_q));
        res += FUN(rn, blob_a, 0, blob_s, blob_b);
    }
    out = res;
}

template<typename T> constexpr void
p_trait_mixture_exponential(
        T& out, T r, T theta, const T* consts, const T* params)
{
    p_trait_mixture_1p<exponential_1d_fun<T>>(out, r, theta, consts, params);
}

template<typename T> constexpr void
p_trait_mixture_gauss(
        T& out, T r, T theta, const T* consts, const T* params)
{
    p_trait_mixture_1p<gauss_1d_fun<T>>(out, r, theta, consts, params);
}

template<typename T> constexpr void
p_trait_mixture_ggauss(
        T& out, T r, T theta, const T* consts, const T* params)
{
    p_trait_mixture_2p<ggauss_1d_fun<T>>(out, r, theta, consts, params);
}

template<typename T> constexpr void
p_trait_mixture_moffat(
        T& out, T r, T theta, const T* consts, const T* params)
{
    p_trait_mixture_2p<moffat_1d_fun<T>>(out, r, theta, consts, params);
}

template <typename T> constexpr void
p_trait_nw_uniform(
        T& out,
        int rnidx, const T* rnodes,
        T r, const T* params)
{
    out = nodewise(r, rnidx, rnodes, params, 0, 1);
}

template <typename T> constexpr void
p_trait_nw_harmonic(
        T& out,
        int rnidx, const T* rnodes, int nrnodes, T r, T theta,
        const T* consts, const T* params)
{
    int k = std::rint(consts[0]);
    T a =     nodewise(r, rnidx, rnodes, params,       0, 1);
    T p = k ? nodewise(r, rnidx, rnodes, params, nrnodes, 1) * DEG_TO_RAD<T> :0;
    out = a * std::cos(k * (theta - p));
}

template<typename T> constexpr void
p_trait_nw_distortion(
        T& out,
        int rnidx, const T* rnodes, int nrnodes, T r, T theta,
        const T* params)
{
    T a = nodewise(r, rnidx, rnodes, params,           0, 1);
    T p = nodewise(r, rnidx, rnodes, params,     nrnodes, 1) * DEG_TO_RAD<T>;
    T s = nodewise(r, rnidx, rnodes, params, 2 * nrnodes, 1);
    T t = wrap_angle(theta - p);
    out = a * std::exp(-(t * t * r * r) / (2 * s * s));
}

// A shape that the polar traits of several families share (PT_UID_*) at
// the point (r, theta) of the plane of a component, in the ring rnidx: the
// default case of the switches of the density and the dispersion, which
// take every shape (see op_trait and dp_trait). The velocity and the
// warps, which take a few, call theirs in their own switches (see
// vp_trait): this whole switch inlined there takes registers that slow
// the kernels of thick disks on a GPU by up to 20%.
template<typename T> constexpr void
p_trait_shape(
        T& out,
        int uid, const T* consts, const T* params,
        int rnidx, const T* rnodes, int nrnodes,
        T r, T theta)
{
    switch (uid)
    {
    case PT_UID_UNIFORM:
        p_trait_uniform(
                out, params);
        break;
    case PT_UID_EXP:
        p_trait_exponential(
                out, r, params);
        break;
    case PT_UID_GAUSS:
        p_trait_gauss(
                out, r, params);
        break;
    case PT_UID_GGAUSS:
        p_trait_ggauss(
                out, r, params);
        break;
    case PT_UID_LORENTZ:
        p_trait_lorentz(
                out, r, params);
        break;
    case PT_UID_MOFFAT:
        p_trait_moffat(
                out, r, params);
        break;
    case PT_UID_SECH2:
        p_trait_sech2(
                out, r, params);
        break;
    case PT_UID_MIXTURE_EXP:
        p_trait_mixture_exponential(
                out, r, theta, consts, params);
        break;
    case PT_UID_MIXTURE_GAUSS:
        p_trait_mixture_gauss(
                out, r, theta, consts, params);
        break;
    case PT_UID_MIXTURE_GGAUSS:
        p_trait_mixture_ggauss(
                out, r, theta, consts, params);
        break;
    case PT_UID_MIXTURE_MOFFAT:
        p_trait_mixture_moffat(
                out, r, theta, consts, params);
        break;
    case PT_UID_NW_UNIFORM:
        p_trait_nw_uniform(
                out, rnidx, rnodes, r, params);
        break;
    case PT_UID_NW_HARMONIC:
        p_trait_nw_harmonic(
                out, rnidx, rnodes, nrnodes, r, theta, consts, params);
        break;
    case PT_UID_NW_DISTORTION:
        p_trait_nw_distortion(
                out, rnidx, rnodes, nrnodes, r, theta, params);
        break;
    default:
        out = NAN;
        assert(false);
        break;
    }
}

// The density of a spiral density wave of m = consts[0] arms (see
// traits.RPTraitSpiral): a cos(m (theta - p) - f), of p = params[0] and
// the tables a and f at the subnodes, after the consts[1] parameters that
// are not node-wise
template<typename T> constexpr void
rp_trait_spiral(
        T& out,
        int rnidx, const T* rnodes, int nrnodes, T r, T theta,
        const T* consts, const T* params)
{
    int m = std::rint(consts[0]);
    int offset = std::rint(consts[1]);
    T p = params[0] * DEG_TO_RAD<T>;
    T a = nodewise(r, rnidx, rnodes, params, offset, 1);
    T f = nodewise(r, rnidx, rnodes, params, offset + nrnodes, 1);
    out = a * std::cos(m * (theta - p) - f);
}

// The density of the cell (i, j) of a map (see rp_trait_map): params[j nx
// + i] on the grid, 0 off it
template<typename T> constexpr T
map_cell(int i, int j, int nx, int ny, const T* params)
{
    return i >= 0 && i < nx && j >= 0 && j < ny ? params[j * nx + i] : 0;
}

// A free map: nx by ny square cells of side step (consts[0], consts[1] and
// consts[2]) in the plane of the disk, centred on its centre, x along
// azimuth 0 and y along azimuth 90 degrees. The cell (i, j) covers [(i -
// nx / 2) step, (i + 1 - nx / 2) step) along x, and likewise along y, and
// has the density params[j nx + i]: all over it (nearest, consts[3] 0; 0
// off the grid), or at its centre (linear, consts[3] 1), bilinear between
// the centres and falling to 0 half a cell beyond the grid (as if the
// cells around it were 0): the cells blurred by a box of one cell, whose
// light changes continuously as the geometry of the disk moves a point
// across them. Either has the total sum(params) step^2.
template<typename T> constexpr void
rp_trait_map(T& out, T x, T y, const T* consts, const T* params)
{
    const int nx = std::rint(consts[0]);
    const int ny = std::rint(consts[1]);
    const T step = consts[2];
    const bool linear = consts[3] != 0;
    // The position in cells from the corner of the grid, or from the
    // centre of its first cell; checked while a float: converting one out
    // of the range of int, or NaN, is undefined
    const T offset = linear ? T(0.5) : T(0);
    const T u = x / step + T(nx) / 2 - offset;
    const T v = y / step + T(ny) / 2 - offset;
    if (!linear)
    {
        out = u >= 0 && u < nx && v >= 0 && v < ny
                ? params[int(v) * nx + int(u)] : 0;
        return;
    }
    if (!(u > -1 && u < nx && v > -1 && v < ny))
    {
        out = 0;
        return;
    }
    const T u0 = std::floor(u);
    const T v0 = std::floor(v);
    const int i = int(u0);
    const int j = int(v0);
    const T wu = u - u0;
    const T wv = v - v0;
    out = (1 - wv) * ((1 - wu) * map_cell(i, j, nx, ny, params)
                      + wu * map_cell(i + 1, j, nx, ny, params))
            + wv * ((1 - wu) * map_cell(i, j + 1, nx, ny, params)
                    + wu * map_cell(i + 1, j + 1, nx, ny, params));
}

// The tails of the density polar traits. A component does not end at
// its last node rl (the nodes say where its node-wise parameters are
// given): beyond it, its density polar traits (but the mixtures of blobs
// and the maps, whole as they are) go on as their value there times the
// exponential exp(-(r - rl) / h), so that the light has no edge to jump
// at. Its scale h follows the log-slope g = d ln|a| / dr of their
// amplitude a at rl: -1 / g where they fall (exact for an exponential
// profile), at most a longest scale, and that scale where they do not.
// The longest scale of a radial profile that falls is rl (its formula
// says how it goes on); of the others (the uniform profile, and the
// node-wise traits, whose last node says where they end) it is the
// edge e of their component, half its last ring (half the last interval
// of its nodes, where a ring code ends: its tail holds about the light
// of that half ring). The radial profiles are taken at rl, and the
// node-wise traits at the radius, of their node-wise values at rl (see
// nodewise; e.g. the phase of a harmonic). See traits.RPTrait.tail_scale,
// which gives the same scales.
//
// The constants of every density polar trait of a component start with
// its edge e; its own follow (see rp_trait, rp_trait_rnd and
// rp_trait_tail_rnd, which take it off).

// Whether a density polar trait has a tail
constexpr bool
rp_trait_has_tail(int uid)
{
    return uid != PT_UID_MIXTURE_EXP && uid != PT_UID_MIXTURE_GAUSS
            && uid != PT_UID_MIXTURE_GGAUSS && uid != PT_UID_MIXTURE_MOFFAT
            && uid != RPT_UID_MAP;
}

// The scale of the tail of a density polar trait of the log-slope g at
// the last node rl of its component, of the edge e
template<typename T> constexpr T
rp_trait_tail_scale(int uid, T g, T rl, T e)
{
    const bool formula = uid >= PT_UID_EXP && uid <= PT_UID_SECH2;
    const T longest = formula ? rl : e;
    return g < 0 ? std::min(-1 / g, longest) : longest;
}

// The log-slope of a density polar trait with a tail at the last node:
// of its radial profile, or of its node-wise amplitude
template<typename T> constexpr T
rp_trait_log_slope(
        int uid, const T* consts, const T* params,
        const T* rnodes, int nrnodes)
{
    const T rl = rnodes[nrnodes - 1];
    const T s = params[1];
    switch (uid)
    {
    case PT_UID_EXP:
        return -1 / s;
    case PT_UID_GAUSS:
        return -rl / (s * s);
    case PT_UID_GGAUSS:
        return -params[2] / s * std::pow(rl / s, params[2] - 1);
    case PT_UID_LORENTZ:
        return -2 * rl / (rl * rl + s * s);
    case PT_UID_MOFFAT:
        return -2 * params[2] * rl / (rl * rl + s * s);
    case PT_UID_SECH2:
        return -2 * std::tanh(rl / s) / s;
    case PT_UID_NW_UNIFORM:
    case PT_UID_NW_HARMONIC:
    case PT_UID_NW_DISTORTION:
        return nodewise_log_slope(rnodes, nrnodes, params, 0);
    case RPT_UID_SPIRAL:
        return nodewise_log_slope(
                rnodes, nrnodes, params, int(std::rint(consts[1])));
    default:
        // (the uniform one: flat)
        return 0;
    }
}

// The tail of a density polar trait at the radius r beyond the last node
// rl, of the edge e: exp(-(r - rl) / h)
template<typename T> constexpr T
rp_trait_tail(
        int uid, const T* consts, const T* params,
        const T* rnodes, int nrnodes, T r, T e)
{
    const T rl = rnodes[nrnodes - 1];
    const T g = rp_trait_log_slope(uid, consts, params, rnodes, nrnodes);
    return std::exp(-(r - rl) / rp_trait_tail_scale(uid, g, rl, e));
}

// A polar trait of the shapes of the density polar traits at the point
// (x, y, r, theta) of the plane of a component, in the ring rnidx: of a
// coefficient of line opacity (which keeps its node-wise values beyond
// the last node, see nodewise), or of a density polar trait within the
// last node (see rp_trait)
template<typename T> constexpr void
op_trait(T& out,
         int uid, const T* consts, const T* params,
         int rnidx, const T* rnodes, int nrnodes,
         T x, T y, T r, T theta)
{
    switch (uid)
    {
    case RPT_UID_SPIRAL:
        rp_trait_spiral(
                out, rnidx, rnodes, nrnodes, r, theta, consts, params);
        break;
    case RPT_UID_MAP:
        rp_trait_map(
                out, x, y, consts, params);
        break;
    default:
        p_trait_shape(
                out, uid, consts, params, rnidx, rnodes, nrnodes, r, theta);
        break;
    }
}

// A density polar trait at the point (x, y, r, theta) of the plane of a
// component, in the ring rnidx; beyond the last node, with its tail (see
// rp_trait_tail): of a radial profile, its value at the last node, and of
// a node-wise trait, its value at the radius (of its node-wise values at
// the last node), times the tail. Its constants start with the edge of
// its component.
template<typename T> constexpr void
rp_trait(T& out,
         int uid, const T* consts, const T* params,
         int rnidx, const T* rnodes, int nrnodes,
         T x, T y, T r, T theta)
{
    const T e = consts[0];
    consts += 1;
    const T rl = rnodes[nrnodes - 1];
    if (!(r > rl) || !rp_trait_has_tail(uid)) {
        op_trait(out, uid, consts, params, rnidx, rnodes, nrnodes,
                 x, y, r, theta);
        return;
    }
    const bool profile = uid <= PT_UID_SECH2;
    op_trait(out, uid, consts, params, rnidx, rnodes, nrnodes,
             x, y, profile ? rl : r, theta);
    out *= rp_trait_tail(uid, consts, params, rnodes, nrnodes, r, e);
}

} // namespace gbkfit
