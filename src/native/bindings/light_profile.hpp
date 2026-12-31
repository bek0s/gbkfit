#pragma once

#include <string>

#include "bindings/arrays.hpp"
#include "core/components/light_profile.hpp"

namespace gbkfit::bindings {

// The arrays of a light profile: the sphere that holds it, its terms, their
// function and its table or its pieces, if any (see
// gbkfit::LightProfileArgs)
template<typename T, typename Device>
struct LightProfileArrays
{
    using Values = Array<Device, const T, nb::ndim<1>>;

    T rmax;
    Values terms;
    Values function;
    Values table;
    Values table_range;
    bool projected_table;
    Values edge;
    Values pieces;

    LightProfileArgs<T>
    args() const
    {
        LightProfileArgs<T> a;
        require(rmax > 0, "rmax must be greater than zero");
        a.rmax = rmax;
        require(terms.shape(0) % 3 == 0,
                "terms needs three values for each term");
        a.nterms = int(terms.shape(0) / 3);
        a.terms = terms.data();
        require(function.shape(0) == 2,
                "function needs two values: c and p");
        a.function = function.data();
        require(table.is_valid() == table_range.is_valid()
                && (!table.is_valid()
                    || (table.shape(0) >= 2 && table_range.shape(0) == 3)),
                "a table needs at least two values, and its range three");
        a.ntable = table.is_valid() ? int(table.shape(0)) : 0;
        a.table = data(table);
        a.table_range = data(table_range);
        require(!projected_table || table.is_valid(),
                "projected_table needs a table");
        a.projected_table = projected_table;
        require(!edge.is_valid()
                || (edge.shape(0) == 1 && a.ntable == 0
                    && !pieces.is_valid()),
                "edge has one value, of terms without a table or pieces");
        a.edge = data(edge);
        require(!pieces.is_valid()
                || (pieces.shape(0) >= 6 && pieces.shape(0) % 6 == 0
                    && a.nterms == 1 && a.ntable == 0),
                "pieces need six values for each piece, and one term "
                "without a table");
        a.npieces = pieces.is_valid() ? int(pieces.shape(0) / 6) : 0;
        a.pieces = data(pieces);
        return a;
    }

    static void
    bind(nb::module_& m, const std::string& suffix)
    {
        nb::class_<LightProfileArrays>(m, ("LightProfile" + suffix).c_str())
                .def(nb::init<T, Values, Values, Values, Values, bool,
                              Values, Values>(),
                        nb::arg("rmax"),
                        nb::arg("terms").noconvert(),
                        nb::arg("function").noconvert(),
                        nb::arg("table").noconvert().none() = nb::none(),
                        nb::arg("table_range").noconvert().none()
                                = nb::none(),
                        nb::arg("projected_table") = false,
                        nb::arg("edge").noconvert().none() = nb::none(),
                        nb::arg("pieces").noconvert().none() = nb::none());
    }
};

} // namespace gbkfit::bindings
