#pragma once

// The rings of a disk that a line of sight crosses

#include <algorithm>
#include <cmath>

#include "core/constants.hpp"

namespace gbkfit {

// Turn a vector (x, y) of the sky into the plane of the node of the given
// index of a disk (transform_posa and transform_incl), with the sines and
// cosines of its posa and incl (sin posa, cos posa, sin incl, cos incl of
// each node, see DiskArgs::posa_incl_sincos)
template<typename T> constexpr void
rnode_turn(T& x, T& y, bool tilted, int index, const T* sincos)
{
    const T* sc = sincos + 4 * (tilted ? index : 0);
    const T xr = - x * sc[0] + y * sc[1];
    const T yr = (- x * sc[1] - y * sc[0]) / sc[3];
    x = xr;
    y = yr;
}

// The radius of a point (x, y) of the sky in the plane of the node of the
// given index of a disk (transform_cpos_posa_incl; see rnode_turn)
template<typename T> constexpr T
rnode_radius(
        T x, T y, bool loose, bool tilted, int index,
        const T* xpos, const T* ypos, const T* sincos)
{
    x -= loose ? xpos[index] : xpos[0];
    y -= loose ? ypos[index] : ypos[0];
    rnode_turn(x, y, tilted, index, sincos);
    return std::sqrt(x * x + y * y);
}

// The derivative of that radius with a step of the point along the vector
// (ux, uy) of the sky (at the centre of the node, where the radius is 0,
// that of a step away from it)
template<typename T> constexpr T
rnode_radius_slope(
        T x, T y, T ux, T uy, bool loose, bool tilted, int index,
        const T* xpos, const T* ypos, const T* sincos)
{
    x -= loose ? xpos[index] : xpos[0];
    y -= loose ? ypos[index] : ypos[0];
    rnode_turn(x, y, tilted, index, sincos);
    rnode_turn(ux, uy, tilted, index, sincos);
    const T r = std::sqrt(x * x + y * y);
    return r > 0 ? (x * ux + y * uy) / r : std::sqrt(ux * ux + uy * uy);
}

// The line of sight through the point (x, y, z) of the sky (along z) in
// the frame of the node of the given index of a disk, of the radius node:
// at the depth t from the point, its position across the axis of the
// ring xr and along the other axis of its plane y = b + t sin_incl, of the
// cylindrical radius sqrt(xr^2 + y^2) (see radius). It is within the ring
// of the node (its radius below the node's) at the depths [lo, hi] of
// [-half_depth, half_depth], none if lo = hi = half_depth.
template<typename T>
struct NodeLine
{
    T xr = 0, b = 0, sin_incl = 0;
    T lo = 0, hi = 0;

    constexpr T
    radius(T t) const
    {
        const T y = b + t * sin_incl;
        return std::sqrt(xr * xr + y * y);
    }

    // The depth where it is closest to the axis of the ring (its radius
    // is least), not a number for a ring seen face-on (the same at every
    // depth)
    constexpr T
    closest() const
    {
        return sin_incl ? -b / sin_incl : T(NAN);
    }
};

// The line of sight through the point (x, y, z) of the sky in the frame of
// the node of the given index of the radius node of a disk (see NodeLine),
// with the sines and cosines of its posa and incl (see the 2d
// rnode_radius). It is within the ring of the node where
// |b + t sin_incl| < sqrt(node^2 - xr^2).
template<typename T> constexpr NodeLine<T>
node_line(
        T x, T y, T z, T half_depth, bool loose, bool tilted, int index,
        T node, const T* xpos, const T* ypos, const T* sincos)
{
    const T* sc = sincos + 4 * (tilted ? index : 0);
    x -= loose ? xpos[index] : xpos[0];
    y -= loose ? ypos[index] : ypos[0];
    // (transform_posa, then transform_incl: transform_lh_rotate_x by incl)
    NodeLine<T> l;
    l.xr = - x * sc[0] + y * sc[1];
    l.b = (- x * sc[1] - y * sc[0]) * sc[3] + z * sc[2];
    l.sin_incl = sc[2];
    l.lo = l.hi = half_depth;
    const T q = node * node - l.xr * l.xr;
    if (!(q > 0))
        return l;
    const T w = std::sqrt(q);
    T lo = -half_depth, hi = half_depth;
    if (l.sin_incl)
    {
        const T t0 = (-w - l.b) / l.sin_incl;
        const T t1 = (w - l.b) / l.sin_incl;
        lo = std::max(std::min(t0, t1), lo);
        hi = std::min(std::max(t0, t1), hi);
    }
    else if (!(std::abs(l.b) < w))
    {
        return l;
    }
    if (lo < hi)
    {
        l.lo = lo;
        l.hi = hi;
    }
    return l;
}

// The pieces of the depths of a line of sight (see NodeLine) within
// exactly one of [lo0, hi0] and [lo1, hi1] (none: lo = hi at the end of
// the depths), fn(t0, t1) for each, at most two
template<typename T, typename F> constexpr void
depth_pieces(T lo0, T hi0, T lo1, T hi1, F fn)
{
    const auto piece = [&](T t0, T t1) {
        if (t0 < t1)
            fn(t0, t1);
    };
    piece(lo0, std::min(hi0, lo1));
    piece(std::max(lo0, hi1), hi0);
    piece(lo1, std::min(hi1, lo0));
    piece(std::max(lo1, hi0), hi1);
}

// The ring of a radius (see ring_index), searched from the ring index (of
// a radius near it: a step or two). A radius that is not a number stays
// in that ring.
template<typename T> constexpr int
ring_index_near(T radius, int index, int nnodes, const T* nodes)
{
    // Linear search for the first node beyond the radius: the outer node
    // of its ring
    while (index < nnodes - 1 && radius >= nodes[index])
        ++index;
    while (index > 1 && radius < nodes[index - 1])
        --index;
    return index;
}

// The ring of a radius (not negative) of a component of the nodes (from
// 0): the index of the node that ends it, the last beyond the last node
// (a component does not end there, see nodewise and rp_trait_tail). A
// radius that is not a number (e.g. of parameters out of their range) is
// in the first ring: its light is NaN, so that it is seen.
template<typename T> constexpr int
ring_index(T radius, int nnodes, const T* nodes)
{
    return ring_index_near(radius, 1, nnodes, nodes);
}

// The search of the rings of the nodes (from 0) of a disk that pass
// through a point of a thin disk (see ring_crossing), or through the line
// of sight of a voxel of a thick one (see SmdiskVoxel): the first node to
// look at, the next, the radius beyond which no ring passes through them,
// and (of a thin disk) of the node before the next, the point's radius in
// its frame and the node's radius less that.
template<typename T>
struct RingCrossings
{
    int first = 0;
    int next = 0;
    T reach = T(INFINITY);
    T radius = 0;
    T d = 0;
};

// Start the search of the rings of the nodes (from 0) of a disk that pass
// through a point (x, y) of the sky of a thin disk (see ring_crossing), or
// through the line of sight within half_depth of the point (x, y, z) of a
// thick one (the depths of its voxel, see SmdiskVoxel), from bounds of its
// radius in the frame of each node (see rnode_radius) by its distance p
// from the centre of the first node, and the bounds of the disk (see
// DiskArgs::ring_bounds): the smallest |cos incl| of the nodes c, the
// largest distance of the centre of a node from that of the first s, and
// between two nodes in a row s1, the largest turn of the axis of the
// rings between two nodes in a row t1, and of a thick disk, the largest
// height of its light above the plane of a ring h. The disk is loose or
// tilted, of the centres (xpos, ypos) and the angles (posa, incl,
// degrees) of its nodes.
//
// A thin disk: in the frame of a node, the radius of the point is between
// p - s and (p + s) / c (the sky stretches by up to 1 / c into the plane
// of a ring). The point is outside the rings of the nodes below the lower
// bound, and inside those of the nodes above the upper.
//
// A thick disk: the points of the line of sight are within half_depth of
// the point, so their cylindrical radius is at most P + s, P = p +
// half_depth, and at least L = sqrt((p - half_depth - s)^2 - h^2) where
// they have light. The radius of a point in the frame of a ring that
// passes through it between the nodes k - 1 and k is within 2 m_k of that
// in the frame of node k, m_k = s_k + (P + s) t_k, the most that it can
// change from one node to the other (s_k, t_k: the distance of their
// centres and the turn of their axes): no ring of light passes through the
// points between them if node k is below L - 2 m_k. The search skips the
// nodes below L - 2 m, m of s1 and t1 (a binary search), then those above
// while that holds of their own steps (a warp that turns fast in some of
// its rings only, e.g. near its centre, has far fewer to search).
template<typename T> constexpr RingCrossings<T>
ring_crossings_start(
        T x, T y, T z, bool thick, T half_depth, int nnodes, const T* nodes,
        bool loose, bool tilted, const T* xpos, const T* ypos,
        const T* posa, const T* incl, const T* bounds)
{
    const T cos_min = bounds[0];
    const T shift = bounds[1];
    const T shift_step = bounds[2];
    const T turn_step = bounds[3];
    const T height = bounds[4];
    x -= xpos[0];
    y -= ypos[0];
    const T p = std::sqrt(x * x + y * y + (thick ? z * z : T(0)));
    RingCrossings<T> s;
    T lower = p - shift;
    T least = 0;
    if (thick)
    {
        s.reach = p + half_depth + shift;
        const T near = std::max(lower - half_depth, T(0));
        least = std::sqrt(std::max(near * near - height * height, T(0)));
        lower = least - 2 * (shift_step + s.reach * turn_step);
    }
    else
    {
        s.reach = (p + shift) / cos_min;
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
    s.first = lo > 0 ? lo - 1 : 0;
    // (of a thick disk, the nodes above it below L - 2 m_k)
    while (thick && s.first + 1 < nnodes)
    {
        const int k = s.first + 1;
        const T shift_k = loose
                ? std::hypot(xpos[k] - xpos[k - 1], ypos[k] - ypos[k - 1])
                : T(0);
        const T turn_k = tilted
                ? (std::abs(incl[k] - incl[k - 1])
                   + std::abs(posa[k] - posa[k - 1])) * DEG_TO_RAD<T>
                : T(0);
        if (!(nodes[k] < least - 2 * (shift_k + s.reach * turn_k)))
            break;
        s.first = k;
    }
    s.next = s.first;
    return s;
}

// The next ring of the nodes (from 0) of a thin loose or tilted disk that
// passes through a point (x, y) of the sky, in the search s (see
// ring_crossings_start): false when there are no more, else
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
        T x, T y, bool loose, bool tilted, int nnodes, const T* nodes,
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
                x, y, loose, tilted, k, xpos, ypos, sincos);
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

} // namespace gbkfit
