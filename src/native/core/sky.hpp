#pragma once

#include <cmath>

#include "core/components/grid_args.hpp"
#include "core/constants.hpp"
#include "core/math/basics.hpp"

namespace gbkfit {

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

// The position (x, y) in the plane of a ring along the axes of its
// patterns, from that along its line of nodes, whose azimuth is theta0
// (radians, see DiskArgs::theta0)
template<typename T> constexpr void
transform_theta0(T& x, T& y, T theta0)
{
    transform_rh_rotate_z(x, y, x, y, theta0);
}

// Inverse of transform_theta0()
template<typename T> constexpr void
transform_theta0_inverse(T& x, T& y, T theta0)
{
    transform_rh_rotate_z(x, y, x, y, -theta0);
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

// The point (xn, yn) of the sky at (x, y) of the grid g, in pixels
template<typename T> constexpr void
gmodel_pixel_to_sky(T x, T y, const GridArgs<T>& g, T& xn, T& yn)
{
    xn = g.spat_zero[0] + x * g.spat_step[0];
    yn = g.spat_zero[1] + y * g.spat_step[1];
    transform_rh_rotate_z(xn, yn, xn, yn, g.spat_rota * DEG_TO_RAD<T>);
}

// The same of a point (x, y, z) of the grid, in voxels, and its depth zn
template<typename T> constexpr void
gmodel_voxel_to_sky(
        T x, T y, T z, const GridArgs<T>& g, T& xn, T& yn, T& zn)
{
    gmodel_pixel_to_sky(x, y, g, xn, yn);
    zn = g.spat_zero[2] + (z + g.slab_zero) * g.spat_step[2];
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

} // namespace gbkfit
