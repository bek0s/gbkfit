#include "core/components/spheroid.hpp"
#include "host/parallel.hpp"
#include "kernels.hpp"

namespace gbkfit::kernels {

template<typename T> void
spheroid_evaluate(
        const SpheroidArgs<T>& a, const GridArgs<T>& g,
        const FieldsArgs<T>& f)
{
    if (a.projected)
    {
        host::for_each_spaxel(g, [&](int x, int y) {
            gmodel_smspheroid_evaluate_pixel(
                    x, y, a, g, LightAdd<host::add<T>>{});
        });
        return;
    }
    with_gmodel_output(g, f, [&]<Output Out>() {
    with_flag(a.theta0 != nullptr, [&]<bool Turned>() {
        host::for_each_spaxel(g, [&](int x, int y) {
            for (int z = 0; z < g.spat_size[2]; ++z) {
                gmodel_smspheroid_evaluate_voxel<Out, Turned>(
                        x, y, z, a, g, f, LightAdd<host::add<T>>{});
            }
        });
    });
    });
}

template void spheroid_evaluate(
        const SpheroidArgs<float>&, const GridArgs<float>&,
        const FieldsArgs<float>&);
template void spheroid_evaluate(
        const SpheroidArgs<double>&, const GridArgs<double>&,
        const FieldsArgs<double>&);

} // namespace gbkfit::kernels
