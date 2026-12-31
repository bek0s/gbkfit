#include "core/components/bar.hpp"
#include "host/parallel.hpp"
#include "kernels.hpp"

namespace gbkfit::kernels {

template<typename T> void
bar_evaluate(
        const BarArgs<T>& a, const GridArgs<T>& g, const FieldsArgs<T>& f)
{
    if (!a.height)
    {
        with_gmodel_output(g, f, [&]<Output Out>() {
            host::for_each_spaxel(g, [&](int x, int y) {
                gmodel_smbar_evaluate_layer<Out>(
                        x, y, a, g, f, LightAdd<host::add<T>>{});
            });
        });
        return;
    }
    if (a.projected)
    {
        host::for_each_spaxel(g, [&](int x, int y) {
            gmodel_smbar_evaluate_pixel(
                    x, y, a, g, LightAdd<host::add<T>>{});
        });
        return;
    }
    with_gmodel_output(g, f, [&]<Output Out>() {
        host::for_each_spaxel(g, [&](int x, int y) {
            for (int z = 0; z < g.spat_size[2]; ++z) {
                gmodel_smbar_evaluate_voxel<Out>(
                        x, y, z, a, g, f, LightAdd<host::add<T>>{});
            }
        });
    });
}

template void bar_evaluate(
        const BarArgs<float>&, const GridArgs<float>&,
        const FieldsArgs<float>&);
template void bar_evaluate(
        const BarArgs<double>&, const GridArgs<double>&,
        const FieldsArgs<double>&);

} // namespace gbkfit::kernels
