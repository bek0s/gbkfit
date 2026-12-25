#pragma once

// Angles, signs, powers, rotations and interpolation

#include <cmath>

#include "core/constants.hpp"

namespace gbkfit {

// The angle (radians) in [-pi, pi]: off by the nearest whole number of
// turns (no loop: an angle that is not finite gives NaN)
template<typename T> constexpr T
wrap_angle(T angle)
{
    return angle - 2 * PI<T> * std::rint(angle / (2 * PI<T>));
}

template <typename T> constexpr int
sign(T x)
{
    return (T{0} < x) - (x < T{0});
}

// x to the power n >= 0, by multiplication: std::pow computes an
// integer power of a float in double precision, which is slow on gpus
template<typename T> constexpr T
ipow(T x, int n)
{
    T result = 1;
    for (int i = 0; i < n; ++i)
        result *= x;
    return result;
}

template<typename T> constexpr void
transform_lh_rotate_x(T& out_y, T& out_z, T y, T z, T theta)
{
    T sintheta = std::sin(theta);
    T costheta = std::cos(theta);
    out_y =   y * costheta + z * sintheta;
    out_z = - y * sintheta + z * costheta;
}

template<typename T> constexpr void
transform_lh_rotate_z(T& out_x, T& out_y, T x, T y, T theta)
{
    T sintheta = std::sin(theta);
    T costheta = std::cos(theta);
//  out_x = + x * costheta + y * sintheta;
//  out_y = - x * sintheta + y * costheta;
    out_x = - x * sintheta + y * costheta;
    out_y = - x * costheta - y * sintheta;
}

template<typename T> constexpr void
transform_rh_rotate_z(T& out_x, T& out_y, T x, T y, T theta)
{
    T sintheta = std::sin(theta);
    T costheta = std::cos(theta);
    out_x = x * costheta - y * sintheta;
    out_y = x * sintheta + y * costheta;
}

template<typename T> constexpr T
lerp(T x, int idx, const T* xdata, const T* ydata, int offset, int stride)
{
    int idx1 = idx - 1;
    int idx2 = idx;
    T x1 = xdata[idx1];
    T x2 = xdata[idx2];
    T y1 = ydata[offset + idx1 * stride];
    T y2 = ydata[offset + idx2 * stride];
    T t = (x - x1) / (x2 - x1);
    return y1 + t * (y2 - y1);
}

template<typename T> constexpr T
lerp(T x, int index, const T* xdata, const T* ydata)
{
    return lerp(x, index, xdata, ydata, 0, 1);
}

} // namespace gbkfit
