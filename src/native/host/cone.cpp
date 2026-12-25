#include "core/components/cone.hpp"
#include "host/parallel.hpp"
#include "kernels.hpp"

namespace gbkfit::kernels {

template<typename T> void
cone_evaluate(
        const ConeArgs<T>& a, const GridArgs<T>& g, const FieldsArgs<T>& f)
{
    with_gmodel_output(g, f, [&]<Output Out>() {
        host::for_each_spaxel(g, [&](int x, int y) {
            for (int z = 0; z < g.spat_size[2]; ++z) {
                gmodel_smcone_evaluate_voxel<Out>(
                        x, y, z, a, g, f, LightAdd<host::add<T>>{});
            }
        });
    });
}

template void cone_evaluate(
        const ConeArgs<float>&, const GridArgs<float>&,
        const FieldsArgs<float>&);
template void cone_evaluate(
        const ConeArgs<double>&, const GridArgs<double>&,
        const FieldsArgs<double>&);

} // namespace gbkfit::kernels
