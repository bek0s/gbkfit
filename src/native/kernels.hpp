#pragma once

// The kernels of a driver, which its bindings call. Each is declared once,
// here, and defined for float and double by the host (host/*.cpp, loops of
// OpenMP) and by cuda (cuda/*.cu, launches on the GPU), each in a module
// of its own, which hides the names it defines from the other. Only the
// arguments of the kernels are included, not their code.

#include "core/components/bar_args.hpp"
#include "core/components/cone_args.hpp"
#include "core/components/disk_args.hpp"
#include "core/components/grid_args.hpp"
#include "core/components/spheroid_args.hpp"
#include "core/cubes/args.hpp"
#include "core/lensing/args.hpp"
#include "core/moments/args.hpp"
#include "core/objective/args.hpp"
#include "core/orbits/args.hpp"
#include "core/transfer/args.hpp"

namespace gbkfit::kernels {

// While it lives, the calling thread runs its kernels on a device (that of
// their arrays: there can be several GPUs), and after, on the device it
// had before. The host is one device.
class DeviceScope
{
public:
    explicit DeviceScope(int device);
    ~DeviceScope();
    DeviceScope(const DeviceScope&) = delete;
    DeviceScope& operator=(const DeviceScope&) = delete;

private:
    int m_device;
    int m_previous;
};

// The components: each adds its light to the outputs of the grid g, or
// writes its fields f (see GridArgs and FieldsArgs)

template<typename T> void
smooth_disk_evaluate(
        const DiskArgs<T>& a, const GridArgs<T>& g, const FieldsArgs<T>& f);

template<typename T> void
cloud_disk_evaluate(
        const DiskArgs<T>& a, const GridArgs<T>& g, const MCDiskArgs<T>& mc,
        const FieldsArgs<T>& f);

template<typename T> void
cone_evaluate(
        const ConeArgs<T>& a, const GridArgs<T>& g, const FieldsArgs<T>& f);

template<typename T> void
spheroid_evaluate(
        const SpheroidArgs<T>& a, const GridArgs<T>& g,
        const FieldsArgs<T>& f);

template<typename T> void
bar_evaluate(
        const BarArgs<T>& a, const GridArgs<T>& g, const FieldsArgs<T>& f);

// The values of the traits of a component at given points
template<typename T> void
trait_values_evaluate(const DiskTraitsArgs<T>& a);

// The march of radiative transfer

// Turn the optical depth of each voxel into that from the viewer to the
// far side of the voxel, in place
template<typename T> void
opacity_accumulate(int size_x, int size_y, int size_z, T* opacity);

template<typename T> void
transfer_march(const TransferArgs<T>& a);

template<typename T> void
transfer_transmission(const TransmissionArgs<T>& a);

// The cubes and their moment maps

template<typename T> void
cube_downscale(const DownscaleArgs<T>& a);

// The convolution goes into dst, then back to the cube src
template<typename T> void
cube_convolve_z(const ConvolveArgs<T>& a, T* cube);

template<typename T> void
cube_regions_sum(const RegionsArgs<T>& a);

template<typename T> void
cube_means(const MeansArgs<T>& a);

template<typename T> void
moments_evaluate(const MomentsArgs<T>& a);

// Of a Gaussian fitted to each spectrum, or with hermite, of a
// Gauss-Hermite series
template<typename T> void
moments_evaluate_gaussian(const MomentsArgs<T>& a, bool hermite);

// Gravitational lenses

template<typename T> void
lens_composite(const CompositeArgs<T>& a);

// The deflections at npoints points (x, y), into alpha_x and alpha_y: over
// pi K of an elliptical layer (see lens_elliptical_point), and over 2 pi K
// of bands of rings (see lens_band_point)

template<typename T> void
lens_elliptical_deflection(
        int npoints, const T* x, const T* y, const LensEllipse<T>& ellipse,
        T* alpha_x, T* alpha_y);

template<typename T> void
lens_band_deflection(
        int npoints, const T* x, const T* y, const LensBands<T>& bands,
        T* alpha_x, T* alpha_y);

// The objective. Its sums are in double precision: a cube can have
// millions of terms.

template<typename T> void
objective_residual(const ResidualArgs<T>& a);

// The sum of the squared or absolute residuals
template<typename T> void
objective_residual_sum(
        const T* residual, int size, bool squared, double* sum);

template<typename T> void
objective_amplitude_sums(const AmplitudeArgs<T>& a);

template<typename T> void
objective_noise_sum(const NoiseArgs<T>& a, double* sum);

// The orbits of the stars of a spheroid

// The potential and the force at each of n points (see
// orbits_potential_point)
template<typename T> void
orbits_potential(
        const PotentialArgs<T>& p, int n, const T* points,
        T* potential, T* forces);

template<typename T> void
orbits_integrate(const OrbitArgs<T>& a);

} // namespace gbkfit::kernels
