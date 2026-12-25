#include <algorithm>
#include <vector>

#include "core/transfer/transfer.hpp"
#include "kernels.hpp"

namespace gbkfit::kernels {

template<typename T> void
opacity_accumulate(int size_x, int size_y, int size_z, T* opacity)
{
    #pragma omp parallel for collapse(2)
    for (int y = 0; y < size_y; ++y)
        for (int x = 0; x < size_x; ++x)
            gmodel_opacity_accumulate(x, y, size_x, size_y, size_z, opacity);
}

// The march with line opacity (HasLineOpacity), or of dust only. Each
// thread adds the light of the channels of the line of sight of its spaxel
// to a spectrum of its own, then to the output. Then the dust of the slab,
// if any, is added to that in front of it.
template<bool HasLineOpacity, typename T> static void
march(const TransferArgs<T>& a)
{
    #pragma omp parallel
    {
    std::vector<T> spectrum(a.spec_size);
    std::vector<T> tau(HasLineOpacity ? a.spec_size : 0);
    std::vector<T> dk(HasLineOpacity ? a.spec_size : 0);

    #pragma omp for collapse(2) schedule(dynamic, 16)
    for (int y = 0; y < a.spat_size[1]; ++y) {
    for (int x = 0; x < a.spat_size[0]; ++x) {
        std::fill(spectrum.begin(), spectrum.end(), T{0});
        gmodel_transfer_march<HasLineOpacity>(
                x, y, 0, a.spec_size, a,
                spectrum.data(), tau.data(), dk.data());
        gmodel_transfer_add_light(
                x, y, 0, a.spec_size, a, spectrum.data());
    }
    }

    if (a.opacity)
    {
        #pragma omp for collapse(2)
        for (int y = 0; y < a.spat_size[1]; ++y)
            for (int x = 0; x < a.spat_size[0]; ++x)
                gmodel_transfer_opacity_front(x, y, a);
    }
    }
}

template<typename T> void
transfer_march(const TransferArgs<T>& a)
{
    if (a.tau)
        march<true>(a);
    else
        march<false>(a);
}

template<typename T> void
transfer_transmission(const TransmissionArgs<T>& a)
{
    #pragma omp parallel for collapse(3)
    for (int r = 0; r < a.nrows; ++r)
        for (int y = 0; y < a.ny; ++y)
            for (int x = 0; x < a.nx; ++x)
                gmodel_transfer_transmission(x, y, r, a);
}

template void opacity_accumulate(int, int, int, float*);
template void opacity_accumulate(int, int, int, double*);
template void transfer_march(const TransferArgs<float>&);
template void transfer_march(const TransferArgs<double>&);
template void transfer_transmission(const TransmissionArgs<float>&);
template void transfer_transmission(const TransmissionArgs<double>&);

} // namespace gbkfit::kernels
