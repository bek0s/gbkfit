#pragma once

// The lensed image of a source

#include <algorithm>
#include <cmath>

#include "core/indices.hpp"
#include "core/lensing/args.hpp"

namespace gbkfit {

// The bilinear interpolation of a plane of a grid of sx by sy pixels at
// the point (px, py), in the pixel coordinates of the grid: its pixels
// (index[k], each of the plane) and their weights (weight[k]); a pixel
// off the grid has the index -1, and the value that the grid has there
// (see lens_sample).
template<typename T>
struct LensSample
{
    long long index[4];
    T weight[4];
};

template<typename T> constexpr LensSample<T>
lens_sample_at(T px, T py, int sx, int sy)
{
    // (a point far off the grid is moved to just off it, where it has
    // the same value, so that its pixel is a valid int)
    px = std::min(std::max(px, T{-2}), T(sx + 1));
    py = std::min(std::max(py, T{-2}), T(sy + 1));
    const int x0 = static_cast<int>(std::floor(px));
    const int y0 = static_cast<int>(std::floor(py));
    const T fx = px - x0;
    const T fy = py - y0;
    LensSample<T> sample{};
    for (int k = 0; k < 4; ++k)
    {
        const int dx = k % 2;
        const int dy = k / 2;
        const int xs = x0 + dx;
        const int ys = y0 + dy;
        sample.weight[k] = (dx ? fx : 1 - fx) * (dy ? fy : 1 - fy);
        sample.index[k] = xs < 0 || ys < 0 || xs >= sx || ys >= sy
                ? -1 : index_2d_to_1d<long long>(xs, ys, sx);
    }
    return sample;
}

// The value of a plane of a grid (of nplane pixels a plane) at a sample
// of it (see lens_sample_at), whose value off the grid is outside
template<typename T> constexpr T
lens_sample(
        const LensSample<T>& sample, const T* data, int plane,
        long long nplane, T outside)
{
    T value = 0;
    for (int k = 0; k < 4; ++k) {
        value += sample.weight[k] * (sample.index[k] < 0
                ? outside : data[plane * nplane + sample.index[k]]);
    }
    return value;
}

// The pixel (x, y) of the channel c of out (see CompositeArgs)
template<typename T> constexpr void
lens_composite(int x, int y, int c, const CompositeArgs<T>& a)
{
    const auto [sx, sy] = a.source_size;
    const long long i = index_2d_to_1d<long long>(x, y, a.size[0]);
    const long long nimage = 1LL * a.size[0] * a.size[1];
    const long long nplane = 1LL * sx * sy;
    const T px = a.source_x ? a.source_x[i] : T(x);
    const T py = a.source_y ? a.source_y[i] : T(y);
    const bool traced = !std::isnan(px) && !std::isnan(py);
    const LensSample<T> sample = traced
            ? lens_sample_at(px, py, sx, sy) : LensSample<T>{};

    T value = 0;
    if (a.emission && traced)
        value = lens_sample(sample, a.emission, c, nplane, T{0});
    if (a.behind)
    {
        T passed = 0;
        for (int s = 0; s < a.subchannels; ++s)
        {
            const int cs = c * a.subchannels + s;
            const T t = a.transmission && traced
                    ? lens_sample(sample, a.transmission, cs, nplane, T{1})
                    : T{1};
            passed += t * a.behind[cs * nimage + i];
        }
        value += passed / a.subchannels;
    }
    a.out[c * nimage + i] = value;
}

} // namespace gbkfit
