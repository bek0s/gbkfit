#pragma once

// The light of a component along a piece of the line of sight

#include <algorithm>
#include <cmath>

#include "core/components/trait_sums.hpp"
#include "core/math/truncated.hpp"
#include "core/traits/height.hpp"
#include "core/traits/polar.hpp"

namespace gbkfit {

// An end of a piece of the line of sight through a voxel of a thick smooth
// disk or a smooth cone (see gmodel_piece_light): its depth t from the
// centre of the voxel, the height h of its point (above the midplane of
// its ring, or from the mid-surface of the walls of a cone), and there the
// change of the height per unit of depth, slope (of a disk, area / volume,
// see gmodel_disk_jacobian), and the volume of the sky that a unit of
// volume of the component takes, both linear in the depth over the piece
// (see SmdiskVoxel::piece and SmconeVoxel::piece)
template<typename T>
struct PieceEnd
{
    T t = 0, h = 0, slope = 0, volume = 1;
};

// The most parts of a piece of the line of sight (see
// gmodel_piece_parts). The last part next to a fold, where the slope of
// the height is 0, is 2^-15 of its side of the fold: its heights span
// 2^-30 of those of the side, over which a height trait is constant to the
// rounding of floats.
constexpr int PIECE_PARTS_MAX = 16;

// The parts of a piece of the line of sight through a voxel from the end
// e0 to the end e1 (see PieceEnd), whose height is monotonic,
// fn(t0, t1, h0, h1, s0, s1) for each: its depths, and the heights and the
// slopes of the height at them. The slope is linear between the ends, and
// the height its integral, a quadratic, scaled to the heights of the ends
// (exact, so that the pieces of a line of sight take each height once).
// The parts are where the slope changes by a factor of 2, from the end of
// the larger slope, finer toward the other: toward a fold, where it is 0,
// PIECE_PARTS_MAX. A piece of no depth has none (a side of a fold that
// rounds to an end of its piece).
template<typename T, typename F> constexpr void
gmodel_piece_parts(const PieceEnd<T>& e0, const PieceEnd<T>& e1, F fn)
{
    const T dt = e1.t - e0.t;
    if (!(dt > 0))
        return;
    const T s0 = e0.slope, s1 = e1.slope;
    const T mean = (s0 + s1) / 2;
    // (at the depth u from e0)
    const auto slope = [&](T u) { return s0 + (s1 - s0) * u / dt; };
    const auto height = [&](T u) {
        const T share = mean ? u * (s0 + slope(u)) / (2 * mean * dt) : u / dt;
        return e0.h + (e1.h - e0.h) * share;
    };
    const T big = std::max(std::abs(s0), std::abs(s1));
    const T small = std::min(std::abs(s0), std::abs(s1));
    const bool rising = std::abs(s1) >= std::abs(s0);
    T u = rising ? dt : T(0);
    T s = big;
    for (int k = 1; ; ++k)
    {
        s /= 2;
        const bool last = !(s > small) || k == PIECE_PARTS_MAX;
        // (the depth where the slope is s, from the end of the larger)
        const T share = last ? T(1) : (big - s) / (big - small);
        const T v = rising ? dt * (1 - share) : dt * share;
        const T u0 = std::min(u, v), u1 = std::max(u, v);
        fn(e0.t + u0, e0.t + u1, height(u0), height(u1), slope(u0),
           slope(u1));
        if (last)
            return;
        u = v;
    }
}

// The fold of a piece of the line of sight from the end e0 to the end e1,
// whose slopes have opposite signs (see PieceEnd): where the slope, linear
// between them, is 0, and the height, its integral, turns (the line of
// sight grazes the layers of the disk, or the walls of the cone, there)
template<typename T> constexpr PieceEnd<T>
gmodel_piece_fold(const PieceEnd<T>& e0, const PieceEnd<T>& e1)
{
    const T u = e0.slope * (e1.t - e0.t) / (e0.slope - e1.slope);
    PieceEnd<T> fold;
    fold.t = e0.t + u;
    fold.h = e0.h + e0.slope * u / 2;
    return fold;
}

// The light of a height trait along a piece of the line of sight (see
// gmodel_piece_trait_light): the integral of its profile over the depths
// of the piece, and the depth t of its centroid (if it has light)
template<typename T>
struct PieceLight
{
    T value = 0, t = 0;
};

// The light of the height trait uid, of the constants and parameters given,
// at the radius rn of the ring of the node rnidx, along the piece of the
// line of sight from the end e0 to the end e1 (see PieceEnd).
//
// The piece is split at its fold, if any, and each side of that in parts
// (see gmodel_piece_parts). A part from the depth t0 to t1, of the heights
// h0 to h1, takes the mean m of the profile between them and the centroid
// of its light, at phi of the span from their middle (see rh_trait_window),
// exact whatever the span (e.g. of a layer thinner than a voxel). Its
// light is at the depth t0 + (t1 - t0) (1/2 + phi), and is
// m (t1 - t0) S / |s|, s the slope of the height there and S the mean one
// of the part. That is exact for a height linear in the depth, for a layer
// thinner than the part (its light is where it crosses the line of sight),
// and for one thicker (its density is even there, its centroid at the
// middle, where s is S).
template<typename T> constexpr PieceLight<T>
gmodel_piece_trait_light(
        const PieceEnd<T>& e0, const PieceEnd<T>& e1,
        int uid, const T* consts, const T* params,
        int rnidx, const T* rnodes, int nrnodes, T rn)
{
    const bool folds = e0.slope * e1.slope < 0;
    const PieceEnd<T> fold = folds ? gmodel_piece_fold(e0, e1) : e1;
    T value = 0, value_t = 0;
    const auto add = [&](T t0, T t1, T h0, T h1, T s0, T s1) {
        Window1d<T> window;
        rh_trait_window(
                window, uid, consts, params, rnidx, rnodes, nrnodes, rn,
                (h0 + h1) / 2, std::abs(h1 - h0) / 2);
        // (no offset without a window: its span may be 0)
        const T phi = window.offset ? window.offset / (h1 - h0) : T(0);
        const T s = s0 + (s1 - s0) * (T(0.5) + phi);
        const T scale = s0 == s1 || !s ? T(1) : (s0 + s1) / (2 * s);
        const T part = window.mean * (t1 - t0) * std::abs(scale);
        value += part;
        value_t += part * (t0 + (t1 - t0) * (T(0.5) + phi));
    };
    // Each side in a loop with one call: a kernel holds a copy of the code
    // of each call, and that of a window is large
    PieceEnd<T> end = e0;
    for (int side = folds ? 0 : 1; side < 2; ++side)
    {
        const PieceEnd<T> next = side == 0 ? fold : e1;
        gmodel_piece_parts(end, next, add);
        end = next;
    }
    PieceLight<T> light;
    light.value = value;
    if (value)
        light.t = value_t / value;
    return light;
}

// The light of a component a (DiskArgs of a thick smooth disk, or ConeArgs)
// along the piece of the line of sight from the end e0 to the end e1 (see
// PieceEnd), in the ring of the node rnidx at the radius rn (of its height
// traits), whose point at the depth t is point(t) (see DiskPoint and
// ConePoint), and if it has any, the point at its centroid, lit.
//
// The light of a density trait is that of its height trait along the piece
// (see gmodel_piece_trait_light), times its polar trait and over the
// volume of the sky that a unit of volume of the component takes (linear
// between the ends), both at the centroid of that light, where the
// selection traits select it. The geometry of parameters out of their
// range (not a number) has the light NaN, so that it is seen.
template<typename A, typename T, typename PointFunT, typename PointT>
constexpr T
gmodel_piece_light(
        const PieceEnd<T>& e0, const PieceEnd<T>& e1, int rnidx, T rn,
        const PointFunT& point, const A& a, PointT& lit)
{
    const bool nan = std::isnan(e0.h + e1.h + e0.slope + e1.slope);

    // Density traits: the light of each, its centroid, and the point there
    T rvalue = 0, weight = 0, weighted_t = 0;
    int nlit = 0;
    gmodel_traits_pairs(a.rpt, a.rht, [&](
            int i, const T* pconsts, const T* pparams, const T* hconsts,
            const T* hparams) {
        if (nan)
            return;
        const PieceLight<T> height = gmodel_piece_trait_light(
                e0, e1, a.rht.uids[i], hconsts, hparams, rnidx, a.rnodes,
                a.nrnodes, rn);
        if (!height.value)
            return;
        const T t = height.t;
        const PointT p = point(t);
        if (!gmodel_selected(
                a.spt, p.rnidx, a.rnodes, a.nrnodes, p.x, p.y, p.rn,
                p.theta))
            return;
        T value = 0;
        rp_trait(
                value, a.rpt.uids[i], pconsts, pparams, p.rnidx, a.rnodes,
                a.nrnodes, p.x, p.y, p.rn, p.theta);
        const T volume = e0.volume
                + (e1.volume - e0.volume) * (t - e0.t) / (e1.t - e0.t);
        value *= height.value / std::abs(volume);
        rvalue += value;
        weight += std::abs(value);
        weighted_t += std::abs(value) * t;
        if (nlit++ == 0)
            lit = p;
    });
    if (nan) {
        rvalue = NAN;
        weighted_t = (e0.t + e1.t) / 2;
        weight = 1;
    }

    // The centroid of the light of all the traits
    if (rvalue && nlit != 1)
        lit = point(weighted_t / weight);
    return rvalue;
}

// The values end0 and end1, at the ends of a piece of the line of sight, of
// the line through the values value0 and value1 at the two points of its
// Gauss-Legendre rule, at sqrt(1/3) of the way from its middle to its ends
template<typename T> constexpr void
gmodel_piece_gauss_ends(T value0, T value1, T& end0, T& end1)
{
    const T mean = (value0 + value1) / 2;
    const T change = std::sqrt(T(3)) / 2 * (value1 - value0);
    end0 = mean - change;
    end1 = mean + change;
}

} // namespace gbkfit
