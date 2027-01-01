#pragma once

#include <array>
#include <map>
#include <string>

#include <nanobind/stl/array.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/string.h>

#include "bindings/arrays.hpp"
#include "core/components/grid_args.hpp"
#include "core/constants.hpp"

namespace gbkfit::bindings {

// The grid that a component is evaluated on: the 3d spatial grid, in
// (x, y, z) order, which can be a slab of planes of a depth axis, and the
// spectral axis; with the positions of its columns, rows and planes and
// the depths of its planes, on the device, for those that are not as far
// apart everywhere (see gbkfit::GridArgs)
template<typename T, typename Device>
struct Grid
{
    using Values = Array<Device, const T, nb::ndim<1>>;

    std::array<int, 3> spat_size;
    std::array<T, 3> spat_step;
    std::array<T, 3> spat_zero;
    T spat_rota;
    int slab_zero;
    int spec_size;
    T spec_step;
    T spec_zero;
    Values points_x;
    Values points_y;
    Values points_z;
    Values depths;

    static void
    bind(nb::module_& m, const std::string& suffix)
    {
        const auto optional = [](const char* name) {
            return nb::arg(name).noconvert().none() = nb::none();
        };
        nb::class_<Grid>(m, ("Grid" + suffix).c_str())
                .def(nb::init<
                                std::array<int, 3>, std::array<T, 3>,
                                std::array<T, 3>, T, int, int, T, T,
                                Values, Values, Values, Values>(),
                        nb::arg("spat_size"), nb::arg("spat_step"),
                        nb::arg("spat_zero"), nb::arg("spat_rota"),
                        nb::arg("slab_zero") = 0,
                        nb::arg("spec_size"), nb::arg("spec_step"),
                        nb::arg("spec_zero"), optional("points_x"),
                        optional("points_y"), optional("points_z"),
                        optional("depths"));
    }
};

// What a component writes on a grid, and what its light takes there: its
// emission lines (of shape (nlines, 3)), the cubes of opacity that dim it
// with their ratios (a row for each line, a column for each cube), the
// outputs, its fields for the march of radiative transfer, and the factors
// of its density and of its light (see gbkfit::GridArgs and
// gbkfit::FieldsArgs)
template<typename T, typename Device>
struct Outputs
{
    using Data = Array<Device, T>;
    using ConstData = Array<Device, const T>;
    using Rows = Array<Device, const T, nb::ndim<2>>;

    Rows lines;
    ConstData opacity;
    Rows opacity_ratios;
    Data image;
    Data scube;
    Data rdata;
    Data rdata_cmp;
    Data ordata;
    Data ordata_cmp;
    Data vdata_cmp;
    Data ddata_cmp;
    Data vdweight_cmp;
    Data vvec_cmp;
    Data fields;
    T rdata_scale;
    T image_scale;

    // The number of values of each output that is given, by its name
    std::map<std::string, size_t>
    sizes() const
    {
        std::map<std::string, size_t> sizes;
        const auto add = [&](const char* name, const Data& output) {
            if (output.is_valid())
                sizes[name] = output.size();
        };
        add("image", image);
        add("scube", scube);
        add("rdata", rdata);
        add("rdata_cmp", rdata_cmp);
        add("ordata", ordata);
        add("ordata_cmp", ordata_cmp);
        add("vdata_cmp", vdata_cmp);
        add("ddata_cmp", ddata_cmp);
        add("vdweight_cmp", vdweight_cmp);
        add("vvec_cmp", vvec_cmp);
        add("fields", fields);
        return sizes;
    }

    static void
    bind(nb::module_& m, const std::string& suffix)
    {
        const auto optional = [](const char* name) {
            return nb::arg(name).noconvert().none() = nb::none();
        };
        nb::class_<Outputs>(m, ("Outputs" + suffix).c_str())
                .def(nb::init<
                                Rows, ConstData, Rows, Data, Data, Data,
                                Data, Data, Data, Data, Data, Data, Data,
                                Data, T, T>(),
                        optional("lines"), optional("opacity"),
                        optional("opacity_ratios"), optional("image"),
                        optional("scube"), optional("rdata"),
                        optional("rdata_cmp"), optional("ordata"),
                        optional("ordata_cmp"), optional("vdata_cmp"),
                        optional("ddata_cmp"), optional("vdweight_cmp"),
                        optional("vvec_cmp"), optional("fields"),
                        nb::arg("rdata_scale") = T{1},
                        nb::arg("image_scale") = T{1})
                .def("sizes", &Outputs::sizes);
    }
};

// The cubes of opacity of the outputs, if any, into the arguments g: a row
// of their ratios for each line of the spectral cube, or one for the image
template<typename T, typename Device> void
opacity_args(GridArgs<T>& g, const Outputs<T, Device>& outputs, size_t nspat)
{
    const auto& opacity = outputs.opacity;
    const auto& ratios = outputs.opacity_ratios;
    require(opacity.is_valid() == ratios.is_valid(),
            "opacity and opacity_ratios go together");
    if (!opacity.is_valid())
        return;
    const size_t nopacity = ratios.shape(1);
    const size_t nrows = outputs.scube.is_valid() ? size_t(g.nlines) : 1;
    require(nopacity >= 1 && nopacity <= size_t(OPACITY_NUM_MAX),
            "opacity_ratios needs a column for each cube of opacity, of "
            "which there are at most " + std::to_string(OPACITY_NUM_MAX));
    require(opacity.size() == nopacity * nspat,
            "opacity needs a cube for each column of opacity_ratios");
    require(ratios.shape(0) == nrows,
            "opacity_ratios needs a row for each line of the spectral "
            "cube, or one row for the image");
    g.nopacity = int(nopacity);
    g.opacity = opacity.data();
    g.opacity_ratios = ratios.data();
}

// The arguments of a component on a grid: of a volume (thick) or of a
// plane (a thin disk)
template<typename T, typename Device> GridArgs<T>
grid_args(
        bool thick, const Grid<T, Device>& grid,
        const Outputs<T, Device>& outputs)
{
    GridArgs<T> g;
    for (int i = 0; i < 3; ++i) {
        g.spat_size[i] = grid.spat_size[i];
        g.spat_step[i] = grid.spat_step[i];
        g.spat_zero[i] = grid.spat_zero[i];
    }
    g.spat_rota = grid.spat_rota;
    g.slab_zero = grid.slab_zero;
    require(g.slab_zero >= 0 && (thick || g.slab_zero == 0),
            "slab_zero must be at least 0, and 0 for a thin disk, which is "
            "evaluated on the whole depth axis");
    const typename Grid<T, Device>::Values* points[2] = {
            &grid.points_x, &grid.points_y};
    for (int i = 0; i < 2; ++i) {
        require(!points[i]->is_valid()
                || points[i]->shape(0) == size_t(g.spat_size[i]),
                "an axis needs a position for each of its points");
        g.spat_points[i] = data(*points[i]);
    }
    require(grid.points_z.is_valid() == grid.depths.is_valid(),
            "planes with positions need their depths");
    if (grid.points_z.is_valid()) {
        g.spat_points[2] = data(grid.points_z);
        g.spat_depths = data(grid.depths);
        g.depth_size = int(grid.points_z.shape(0));
        require(grid.depths.shape(0) == size_t(g.depth_size)
                && g.slab_zero + g.spat_size[2] <= g.depth_size,
                "the positions and the depths of planes are those of the "
                "whole depth axis");
    }
    g.spec_size = grid.spec_size;
    g.spec_step = grid.spec_step;
    g.spec_zero = grid.spec_zero;

    const auto& lines = outputs.lines;
    require(!lines.is_valid() || lines.shape(1) == 3,
            "lines must have shape (nlines, 3)");
    g.nlines = lines.is_valid() ? int(lines.shape(0)) : 0;
    g.lines = data(lines);
    require(!outputs.scube.is_valid() || g.nlines > 0,
            "a spectral cube needs at least one line");

    const size_t nimage = size_t(g.spat_size[0]) * g.spat_size[1];
    const size_t nspat = nimage * g.spat_size[2];
    const auto output = [](
            const auto& array, size_t size, const char* name) {
        require(!array.is_valid() || array.size() == size,
                std::string(name) + " has the wrong number of elements");
        return data(array);
    };
    opacity_args(g, outputs, nspat);
    g.image = output(outputs.image, nimage, "image");
    g.scube = output(outputs.scube, nimage * g.spec_size, "scube");
    g.rdata = output(outputs.rdata, nspat, "rdata");
    g.rdata_cmp = output(outputs.rdata_cmp, nspat, "rdata_cmp");
    g.ordata = output(outputs.ordata, nspat, "ordata");
    g.ordata_cmp = output(outputs.ordata_cmp, nspat, "ordata_cmp");
    g.vdata_cmp = output(outputs.vdata_cmp, nspat, "vdata_cmp");
    g.ddata_cmp = output(outputs.ddata_cmp, nspat, "ddata_cmp");
    g.vdweight_cmp = output(outputs.vdweight_cmp, nspat, "vdweight_cmp");
    // Three planes: its parts along x, y and the line of sight
    g.vvec_cmp = output(outputs.vvec_cmp, 3 * nspat, "vvec_cmp");
    g.rdata_scale = outputs.rdata_scale;
    g.image_scale = outputs.image_scale;
    return g;
}

// The fields for the march that a component writes on the grid g instead
// of its light: of a volume (thick), j, v and s and nopaque planes of line
// opacity, of the 3d grid; of a plane, four images
template<typename T, typename Device> FieldsArgs<T>
fields_args(
        bool thick, int nopaque, const GridArgs<T>& g,
        const Outputs<T, Device>& outputs)
{
    const auto& fields = outputs.fields;
    require(!fields.is_valid() || !(g.image || g.scube || g.opacity),
            "fields replace the image, the spectral cube and the opacity");
    // There are at most as many lines with line opacity as traits
    require(!fields.is_valid() || nopaque <= TRAIT_NUM_MAX,
            "line opacity takes at most " + std::to_string(TRAIT_NUM_MAX)
            + " lines");
    const size_t nimage = size_t(g.spat_size[0]) * g.spat_size[1];
    const size_t size = thick ? (3 + nopaque) * nimage * g.spat_size[2]
                              : 4 * nimage;
    require(!fields.is_valid() || fields.size() == size,
            "fields has the wrong number of elements");
    FieldsArgs<T> f;
    f.fields = data(fields);
    return f;
}

} // namespace gbkfit::bindings
