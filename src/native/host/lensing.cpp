#include "core/lensing/composite.hpp"
#include "core/lensing/layers.hpp"
#include "kernels.hpp"

namespace gbkfit::kernels {

template<typename T> void
lens_composite(const CompositeArgs<T>& a)
{
    #pragma omp parallel for collapse(3)
    for (int z = 0; z < a.size[2]; ++z)
        for (int y = 0; y < a.size[1]; ++y)
            for (int x = 0; x < a.size[0]; ++x)
                gbkfit::lens_composite(x, y, z, a);
}

template<typename T> void
lens_elliptical_deflection(
        int npoints, const T* x, const T* y, const LensEllipse<T>& ellipse,
        T* alpha_x, T* alpha_y)
{
    #pragma omp parallel for schedule(dynamic, 256)
    for (int i = 0; i < npoints; ++i)
        lens_elliptical_point(x[i], y[i], ellipse, alpha_x[i], alpha_y[i]);
}

template<typename T> void
lens_band_deflection(
        int npoints, const T* x, const T* y, const LensBands<T>& bands,
        T* alpha_x, T* alpha_y)
{
    #pragma omp parallel for schedule(dynamic, 64)
    for (int i = 0; i < npoints; ++i)
        lens_band_point(x[i], y[i], bands, alpha_x[i], alpha_y[i]);
}

template void lens_composite(const CompositeArgs<float>&);
template void lens_composite(const CompositeArgs<double>&);
template void lens_elliptical_deflection(
        int, const float*, const float*, const LensEllipse<float>&, float*,
        float*);
template void lens_elliptical_deflection(
        int, const double*, const double*, const LensEllipse<double>&, double*,
        double*);
template void lens_band_deflection(
        int, const float*, const float*, const LensBands<float>&, float*,
        float*);
template void lens_band_deflection(
        int, const double*, const double*, const LensBands<double>&, double*,
        double*);

} // namespace gbkfit::kernels
