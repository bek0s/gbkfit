#pragma once

namespace gbkfit {

// The moment maps of a cube: of the given orders (sorted), into mmaps_d (an
// image for each order), with their mask in mmaps_m (0 where they are
// masked), and with the weights of the cube (cube_w), those of the maps in
// mmaps_w. They are the moments of each spectrum (see moments_spectrum),
// or of a Gaussian or a Gauss-Hermite series fitted to it (see
// moments_gaussian, which takes no weights). The spectra whose moment 0 is
// not above the cutoff are masked. Plain data, so that it can be passed by
// value to a cuda kernel.
template<typename T>
struct MomentsArgs
{
    // The size of the cube along x, y and z, and its spectral axis
    int size[3] = {0, 0, 0};
    T step_z = 0;
    T zero_z = 0;

    const T* cube_d = nullptr;
    const T* cube_w = nullptr;

    T cutoff = 0;
    int norders = 0;
    const int* orders = nullptr;

    T* mmaps_d = nullptr;
    T* mmaps_m = nullptr;
    T* mmaps_w = nullptr;
};

} // namespace gbkfit
