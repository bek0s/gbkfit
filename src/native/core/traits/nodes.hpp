#pragma once

// Values between the nodes of the rings

#include <algorithm>

#include "core/math/basics.hpp"

namespace gbkfit {

// The node-wise value (of the values ydata[offset + i * stride] at the
// nodes xdata) at x, in the interval of the nodes that ends at the node
// idx (see ring_index): linear in it, and beyond the last node, that at
// the last node (a component keeps its node-wise values beyond its last
// node; its density traits have tails, see rp_trait_tail)
template<typename T> constexpr T
nodewise(T x, int idx, const T* xdata, const T* ydata, int offset, int stride)
{
    return lerp(std::min(x, xdata[idx]), idx, xdata, ydata, offset, stride);
}

template<typename T> constexpr T
nodewise(T x, int idx, const T* xdata, const T* ydata)
{
    return nodewise(x, idx, xdata, ydata, 0, 1);
}

// The derivative with x of the node-wise value (see nodewise): the slope of
// the interval of the nodes that ends at the node idx, and 0 from the last
// node on, where the value stays
template<typename T> constexpr T
nodewise_slope(
        T x, int idx, const T* xdata, const T* ydata, int offset, int stride)
{
    if (!(x < xdata[idx]))
        return 0;
    const T y1 = ydata[offset + (idx - 1) * stride];
    const T y2 = ydata[offset + idx * stride];
    return (y2 - y1) / (xdata[idx] - xdata[idx - 1]);
}

template<typename T> constexpr T
nodewise_slope(T x, int idx, const T* xdata, const T* ydata)
{
    return nodewise_slope(x, idx, xdata, ydata, 0, 1);
}

// The node that ends the interval of nodes of the radius r, in the ring of
// the node rnidx (see lerp)
template<typename T> constexpr int
ring_node(T r, int rnidx, const T* rnodes)
{
    return r < rnodes[rnidx] ? rnidx : rnidx + 1;
}

// The node-wise value (of the values params[offset + i] at the nodes) at the
// radius r of the ring of the node rnidx
template<typename T> constexpr T
ring_nodewise(T r, int rnidx, const T* rnodes, const T* params, int offset)
{
    return nodewise(r, ring_node(r, rnidx, rnodes), rnodes, params, offset, 1);
}

// The log-slope at the last node of a node-wise amplitude (of the values
// params[offset + i] at the nodes): that of its last interval
template<typename T> constexpr T
nodewise_log_slope(const T* rnodes, int nrnodes, const T* params, int offset)
{
    const int n = nrnodes - 1;
    const T a = params[offset + n];
    return (a - params[offset + n - 1]) / ((rnodes[n] - rnodes[n - 1]) * a);
}

} // namespace gbkfit
