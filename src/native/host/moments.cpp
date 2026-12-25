#include <algorithm>
#include <vector>

#include "core/indices.hpp"
#include "core/moments/moments.hpp"
#include "kernels.hpp"

namespace gbkfit::kernels {

// The number of pixels of a row whose spectra are copied together by
// for_each_spectrum
static constexpr int SPECTRA_TILE = 128;

// Call f(x, y, spectrum_d, spectrum_w) for each pixel (x, y) of a cube
// (and of its weights, if any) in parallel, with the spectra of the pixel
// in contiguous copies. Reading the spectra from the cube, a whole channel
// apart, misses the cache on every value when the size of a channel is a
// power of two (all values then map to the same cache set). So the
// spectra of a tile of pixels of a row are copied first, reading each
// channel of the tile contiguously, and one value more than the spectrum
// apart, for the same reason.
template<typename T, typename F> static void
for_each_spectrum(const MomentsArgs<T>& a, F f)
{
    const auto [size_x, size_y, size_z] = a.size;
    const T* cube_d = a.cube_d;
    const T* cube_w = a.cube_w;
    const int ntiles = (size_x + SPECTRA_TILE - 1) / SPECTRA_TILE;
    const int pitch = size_z + 1;

    // Parallelization: per tile of a row
    #pragma omp parallel
    {
    std::vector<T> spectra_d(SPECTRA_TILE * pitch);
    std::vector<T> spectra_w(cube_w ? SPECTRA_TILE * pitch : 0);

    #pragma omp for collapse(2) schedule(dynamic)
    for (int y = 0; y < size_y; ++y) {
    for (int tile = 0; tile < ntiles; ++tile) {

    const int x0 = tile * SPECTRA_TILE;
    const int n = std::min(SPECTRA_TILE, size_x - x0);
    for (int z = 0; z < size_z; ++z)
    {
        const int idx = index_3d_to_1d(x0, y, z, size_x, size_y);
        for (int i = 0; i < n; ++i)
        {
            spectra_d[i * pitch + z] = cube_d[idx + i];
            if (cube_w)
                spectra_w[i * pitch + z] = cube_w[idx + i];
        }
    }
    for (int i = 0; i < n; ++i)
    {
        f(x0 + i, y,
          &spectra_d[i * pitch], cube_w ? &spectra_w[i * pitch] : nullptr);
    }

    }
    }
    }
}


template<typename T> void
moments_evaluate(const MomentsArgs<T>& a)
{
    for_each_spectrum(
            a, [&](int x, int y, const T* spectrum_d, const T* spectrum_w) {
        moments_spectrum(x, y, spectrum_d, spectrum_w, 1, a);
    });
}

template<typename T> void
moments_evaluate_gaussian(const MomentsArgs<T>& a, bool hermite)
{
    for_each_spectrum(a, [&](int x, int y, const T* spectrum, const T*) {
        if (hermite)
            moments_gaussian<true>(x, y, spectrum, 1, a);
        else
            moments_gaussian<false>(x, y, spectrum, 1, a);
    });
}

template void moments_evaluate(const MomentsArgs<float>&);
template void moments_evaluate(const MomentsArgs<double>&);
template void moments_evaluate_gaussian(const MomentsArgs<float>&, bool);
template void moments_evaluate_gaussian(const MomentsArgs<double>&, bool);

} // namespace gbkfit::kernels
