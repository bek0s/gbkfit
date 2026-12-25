#pragma once

#include <cmath>
#include <map>
#include <string>

#include <nanobind/stl/map.h>
#include <nanobind/stl/string.h>

#include "bindings/arrays.hpp"
#include "bindings/fixed_sums.hpp"
#include "core/components/disk_args.hpp"
#include "core/components/grid_args.hpp"
#include "core/fixed_sums.hpp"

namespace gbkfit::bindings {

// The words of the sums in fixed point of the clouds, by the name of their
// output, and the flag of a term out of their range
template<typename Device>
using CloudWords = std::map<
        std::string, Array<Device, unsigned long long, nb::ndim<2>>>;
template<typename Device>
using CloudFlag = Array<Device, int, nb::ndim<1>>;

// The sums in fixed point that the clouds of a disk on the grid g add to
// (see gbkfit::CloudSums), of the words in sums: an array for each output
// that g has and for the fields f, of a row for each value of the output
// (and of the fields, a plane more, of the absolute light of the clouds,
// see gmodel_mcdisk_write_voxel), of two words for float64 and the outputs
// of light weighted by velocity, dispersion or line opacity, else one; and
// their flag bad (see fixed_add). The unit of each comes from a bound of
// its terms (see fixed_plane): of the sum of the absolute fluxes of the
// clouds (light) and of the lines of the spectral cube (line_flux).
// nopaque is the number of fields of line opacity.
template<typename T, typename Device> CloudSums<T>
cloud_sums_args(
        const GridArgs<T>& g, const FieldsArgs<T>& f, int nopaque,
        const CloudWords<Device>& sums, const CloudFlag<Device>& bad,
        double light, double line_flux)
{
    // The weighted terms (see fixed_add_weighted): velocities and
    // dispersions (km/s) are within the speed of light (2^19 km/s), the
    // moments of the fields within the square of twice it, and
    // coefficients of line opacity 1/S within 2^41, of S in any unit. Two
    // words keep 2^-85 of the bound, so a generous one costs nothing.
    constexpr double WEIGHTED = FIXED_FACTOR_MAX;
    // The clouds add their surface brightness, see
    // gmodel_mcdisk_evaluate_cloud, and the cube per unit of its spectral
    // axis, see gmodel_line_channels
    const double surface = light
            / std::abs(double(g.spat_step[0]) * g.spat_step[1]);
    const long long nimage = 1LL * g.spat_size[0] * g.spat_size[1];
    const long long nspat = nimage * g.spat_size[2];
    size_t used = 0;
    const auto plane = [&](
            const std::string& name, const void* output, long long size,
            double bound, bool weighted) {
        if (!output)
            return FixedPlane<T>();
        const auto it = sums.find(name);
        require(it != sums.end(), "the sums of the clouds need " + name);
        ++used;
        return fixed_plane_of<T>(
                "sums['" + name + "']", it->second, size,
                weighted || sizeof(T) == 8, bound, bad);
    };
    CloudSums<T> s;
    s.image = plane(
            "image", g.image, nimage,
            surface * std::abs(double(g.image_scale)), false);
    s.scube = plane(
            "scube", g.scube, nimage * g.spec_size,
            surface * line_flux / std::abs(double(g.spec_step)), false);
    s.rdata = plane(
            "rdata", g.rdata, nspat,
            surface * std::abs(double(g.rdata_scale)), false);
    s.rdata_cmp = plane("rdata_cmp", g.rdata_cmp, nspat, surface, false);
    s.ordata = plane("ordata", g.ordata, nspat, surface, false);
    s.ordata_cmp = plane("ordata_cmp", g.ordata_cmp, nspat, surface, false);
    s.vdata_cmp = plane(
            "vdata_cmp", g.vdata_cmp, nspat, surface * WEIGHTED, true);
    s.ddata_cmp = plane(
            "ddata_cmp", g.ddata_cmp, nspat, surface * WEIGHTED, true);
    s.vdweight_cmp = plane(
            "vdweight_cmp", g.vdweight_cmp, nspat, surface, false);
    s.vvec_cmp = plane(
            "vvec_cmp", g.vvec_cmp, 3 * nspat, surface * WEIGHTED, true);
    s.fields = plane(
            "fields", f.fields, (4 + nopaque) * nspat, surface * WEIGHTED,
            true);
    require(used == sums.size(),
            "sums has words of an output that is not given");
    s.bad = bad.data();
    return s;
}

} // namespace gbkfit::bindings
