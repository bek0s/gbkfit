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

// The position of the column, row or plane i of the grid g along its axis
// (0, 1 or 2: x, y or z; see GridArgs::spat_points)
template<typename T> constexpr T
gmodel_axis_position(int axis, int i, const GridArgs<T>& g)
{
    return g.spat_points[axis] ? g.spat_points[axis][i]
            : g.spat_zero[axis] + i * g.spat_step[axis];
}

// The point (xn, yn) of the sky at the pixel (x, y) of the grid g
template<typename T> constexpr void
gmodel_pixel_to_sky(int x, int y, const GridArgs<T>& g, T& xn, T& yn)
{
    xn = gmodel_axis_position(0, x, g);
    yn = gmodel_axis_position(1, y, g);
    transform_rh_rotate_z(xn, yn, xn, yn, g.spat_rota * DEG_TO_RAD<T>);
}

// The same of the voxel (x, y, z) of the grid, and its depth zn
template<typename T> constexpr void
gmodel_voxel_to_sky(
        int x, int y, int z, const GridArgs<T>& g, T& xn, T& yn, T& zn)
{
    gmodel_pixel_to_sky(x, y, g, xn, yn);
    zn = gmodel_axis_position(2, z + g.slab_zero, g);
}

// The length of the plane z of the grid g along the line of sight, of the
// sign of its spat_step
template<typename T> constexpr T
gmodel_plane_length(int z, const GridArgs<T>& g)
{
    return g.spat_depths ? g.spat_depths[z + g.slab_zero] : g.spat_step[2];
}

// Where the depth zn is along the depth axis of the grid g, in planes from
// the first of the whole axis: a whole number at the position of a plane
// (which can be off the grid)
template<typename T> constexpr T
gmodel_depth_to_plane(T zn, const GridArgs<T>& g)
{
    if (!g.spat_depths)
        return (zn - g.spat_zero[2]) / g.spat_step[2];
    // The plane that holds it, or the one next to it off the grid: the
    // last one that starts before it (a search in halves)
    int first = 0;
    int last = g.depth_size - 1;
    while (first < last) {
        const int i = (first + last + 1) / 2;
        const T start = (zn - g.spat_points[2][i]) / g.spat_depths[i];
        if (start >= T(-0.5))
            first = i;
        else
            last = i - 1;
    }
    return first + (zn - g.spat_points[2][first]) / g.spat_depths[first];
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
