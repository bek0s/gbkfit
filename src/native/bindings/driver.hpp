#pragma once

#include <string>

#include "bindings/bar.hpp"
#include "bindings/components.hpp"
#include "bindings/cone.hpp"
#include "bindings/cubes.hpp"
#include "bindings/disk.hpp"
#include "bindings/grid.hpp"
#include "bindings/lensing.hpp"
#include "bindings/light_profile.hpp"
#include "bindings/moments.hpp"
#include "bindings/objective.hpp"
#include "bindings/orbits.hpp"
#include "bindings/spheroid.hpp"
#include "bindings/trait_set.hpp"
#include "bindings/transfer.hpp"

namespace gbkfit::bindings {

// Bind the classes that the module of every driver has, of the precision T
// and for the memory of Device: they call the kernels that the module
// defines (see kernels.hpp). Their names end with suffix.
template<typename T, typename Device> void
bind_driver(nb::module_& m, const std::string& suffix)
{
    TraitSetArrays<T, Device>::bind(m, suffix);
    DiskArrays<T, Device>::bind(m, suffix);
    ConeArrays<T, Device>::bind(m, suffix);
    LightProfileArrays<T, Device>::bind(m, suffix);
    SpheroidArrays<T, Device>::bind(m, suffix);
    BarArrays<T, Device>::bind(m, suffix);
    Grid<T, Device>::bind(m, suffix);
    Outputs<T, Device>::bind(m, suffix);
    Components<T, Device>::bind(m, suffix);
    TransferEmitterArrays<T, Device>::bind(m, suffix);
    Transfer<T, Device>::bind(m, suffix);
    Cubes<T, Device>::bind(m, suffix);
    Moments<T, Device>::bind(m, suffix);
    Lensing<T, Device>::bind(m, suffix);
    Objective<T, Device>::bind(m, suffix);
    Orbits<T, Device>::bind(m, suffix);
}

} // namespace gbkfit::bindings
