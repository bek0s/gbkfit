#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <vector>
// #include <iostream>

#include <omp.h>

#include <gbkfit/dmodel/dmodels.hpp>
#include <gbkfit/gmodel/gmodels.hpp>
#include <gbkfit/gmodel/transfer.hpp>
#include <gbkfit/lensing/layers.hpp>
#include <gbkfit/objective/objective.hpp>
#include <gbkfit/orbits/orbits.hpp>

namespace gbkfit::host::kernels {

template<typename T> inline void
atomic_add(T* addr, T val)
{
    #pragma omp atomic update
    addr[0] += val;
}

// A plain add, for outputs that one thread writes to
template<typename T> inline void
add(T* addr, T val)
{
    addr[0] += val;
}

template<typename T> void
math_complex_multiply_and_scale(
        std::complex<T>* arr1, const std::complex<T>* arr2, int n, T scale)
{
    // Parallelization: per item in arr1/arr2
    #pragma omp parallel for
    for(int i = 0; i < n; ++i)
    {
        const T ar = arr1[i].real(), ai = arr1[i].imag();
        const T br = arr2[i].real(), bi = arr2[i].imag();
        arr1[i] = {(ar*br - ai*bi) * scale, (ar*bi + ai*br) * scale};
    }
}

template<typename T> void
dmodel_dcube_downscale(
        int scale_x, int scale_y, int scale_z,
        int offset_x, int offset_y, int offset_z,
        int src_size_x, int src_size_y, int src_size_z,
        int dst_size_x, int dst_size_y, int dst_size_z,
        const T* src_dcube, T* dst_dcube)
{
    // Parallelization: per 3d position in the dst dcube
    #pragma omp parallel for collapse(3)
    for(int z = 0; z < dst_size_z; ++z) {
    for(int y = 0; y < dst_size_y; ++y) {
    for(int x = 0; x < dst_size_x; ++x) {

    gbkfit::dmodel_dcube_downscale(
            x, y, z,
            scale_x, scale_y, scale_z,
            offset_x, offset_y, offset_z,
            src_size_x, src_size_y, src_size_z,
            dst_size_x, dst_size_y, dst_size_z,
            src_dcube, dst_dcube);

    }
    }
    }
}

// The number of pixels of a row whose spectra are copied together by
// for_each_spectrum
constexpr int SPECTRA_TILE = 128;

// Call f(x, y, spectrum_d, spectrum_w) for each pixel (x, y) of a cube
// (and of its weights, if any) in parallel, with the spectra of the pixel
// in contiguous copies. Reading the spectra from the cube, a whole channel
// apart, misses the cache on every value when the size of a channel is a
// power of two (all values then map to the same cache set). So the
// spectra of a tile of pixels of a row are copied first, reading each
// channel of the tile contiguously, and one value more than the spectrum
// apart, for the same reason.
template<typename T, typename F> void
for_each_spectrum(
        int size_x, int size_y, int size_z,
        const T* cube_d, const T* cube_w, F f)
{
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
dmodel_mmaps_moments(
        int size_x, int size_y, int size_z,
        T step_z, T zero_z,
        const T* dcube_d,
        const T* dcube_w,
        T cutoff,
        int norders,
        const int* orders,
        T* mmaps_d,
        T* mmaps_m,
        T* mmaps_w)
{
    for_each_spectrum(
            size_x, size_y, size_z, dcube_d, dcube_w,
            [&](int x, int y, const T* spectrum_d, const T* spectrum_w) {
        gbkfit::dmodel_mmaps_moments(
                x, y,
                size_x, size_y, size_z,
                step_z, zero_z,
                spectrum_d, spectrum_w, 1,
                cutoff, norders, orders,
                mmaps_d, mmaps_m, mmaps_w);
    });
}

template<bool Hermite, typename T> void
dmodel_mmaps_gaussian(
        int size_x, int size_y, int size_z,
        T step_z, T zero_z,
        const T* dcube_d,
        T cutoff, int norders, const int* orders,
        T* mmaps_d, T* mmaps_m)
{
    for_each_spectrum(
            size_x, size_y, size_z, dcube_d, static_cast<const T*>(nullptr),
            [&](int x, int y, const T* spectrum, const T*) {
        gbkfit::dmodel_mmaps_gaussian<Hermite>(
                x, y,
                size_x, size_y, size_z,
                step_z, zero_z,
                spectrum, 1,
                cutoff, norders, orders,
                mmaps_d, mmaps_m);
    });
}

template<typename T> void
dmodel_dcube_convolve_z(
        int size_x, int size_y, int size_z,
        int nk, const T* kernels, T* cube, T* scratch)
{
    // Parallelization: per row of the dcube
    #pragma omp parallel for collapse(2)
    for (int z = 0; z < size_z; ++z) {
    for (int y = 0; y < size_y; ++y) {

    gbkfit::dmodel_dcube_convolve_z_row(
            y, z, size_x, size_y, size_z, nk, kernels, cube, scratch);

    }
    }

    const long long n = (long long)size_x * size_y * size_z;
    #pragma omp parallel for
    for (long long i = 0; i < n; ++i)
        cube[i] = scratch[i];
}

template<typename T> void
dmodel_lens_composite(
        int nx, int ny, int nz, int sx, int sy, int subchannels,
        const T* source_x, const T* source_y,
        const T* emission, const T* transmission, const T* behind,
        T* out)
{
    // Parallelization: per 3d position in out
    #pragma omp parallel for collapse(3)
    for (int z = 0; z < nz; ++z) {
    for (int y = 0; y < ny; ++y) {
    for (int x = 0; x < nx; ++x) {

    gbkfit::dmodel_lens_composite(
            x, y, z, nx, ny, sx, sy, subchannels, source_x, source_y,
            emission, transmission, behind, out);

    }
    }
    }
}

// The deflection over pi K of an elliptical layer (see
// gbkfit::lens_elliptical_point) at npoints points (x, y), into alpha_x
// and alpha_y
template<typename T> void
lens_elliptical_deflection(
        int npoints, const T* x, const T* y,
        const gbkfit::LensEllipse<T>& ellipse, T* alpha_x, T* alpha_y)
{
    // Parallelization: per point
    #pragma omp parallel for schedule(dynamic, 256)
    for (int i = 0; i < npoints; ++i)
        gbkfit::lens_elliptical_point(
                x[i], y[i], ellipse, alpha_x[i], alpha_y[i]);
}

// The deflection over 2 pi K of bands of rings (see
// gbkfit::lens_band_point) at npoints points (x, y), into alpha_x and
// alpha_y
template<typename T> void
lens_band_deflection(
        int npoints, const T* x, const T* y,
        const gbkfit::LensBands<T>& bands, T* alpha_x, T* alpha_y)
{
    // Parallelization: per point
    #pragma omp parallel for schedule(dynamic, 64)
    for (int i = 0; i < npoints; ++i)
        gbkfit::lens_band_point(x[i], y[i], bands, alpha_x[i], alpha_y[i]);
}

template<typename T> void
dmodel_regions_sum(
        int nregions, int npix, int size_z,
        const int* indptr, const int* indices, const T* weights,
        const T* cube, T* out)
{
    // Parallelization: per region and channel
    #pragma omp parallel for collapse(2)
    for (int z = 0; z < size_z; ++z) {
    for (int r = 0; r < nregions; ++r) {

    gbkfit::dmodel_regions_sum(
            r, z,
            nregions, npix,
            indptr, indices, weights,
            cube, out);

    }
    }
}

template<
        typename T, bool HasOpacity, bool HasFields, bool HasLineOpacity,
        bool FullKinematics, bool HasVectors>
void
gmodel_mcdisk_evaluate(
        const DiskArgs<T>& a, const GridArgs<T>& g, const MCDiskArgs<T>& mc,
        const FieldsArgs<T>& f)
{
    // Parallelization: per cloud (each has its own stream of random
    // numbers; see gmodel_mcdisk_evaluate_cloud)
    #pragma omp parallel for
    for(int ci = 0; ci < mc.nclouds; ++ci)
    {
        gbkfit::gmodel_mcdisk_evaluate_cloud<
                atomic_add<T>, HasOpacity, HasFields, HasLineOpacity,
                FullKinematics, HasVectors>(ci, a, g, mc, f);
    }

    // The fields of each voxel, from the moments of its clouds.
    // Parallelization: per voxel
    if (HasFields) {
        const long long nspat = 1LL * g.spat_size[0] * g.spat_size[1]
                * g.spat_size[2];
        #pragma omp parallel for
        for (long long idx = 0; idx < nspat; ++idx)
            gbkfit::gmodel_mcdisk_fields_moments(idx, a, g, f);
    }
}

template<
        typename T, bool HasOpacity, bool HasFields, bool HasLineOpacity,
        bool FullKinematics>
void
gmodel_smdisk_evaluate(
        const DiskArgs<T>& a, const GridArgs<T>& g, const FieldsArgs<T>& f)
{
    // Parallelization: per 2d spatial position. Each thread evaluates the
    // voxels of its spaxels in turn, so their light is added to the
    // spaxel without atomics, and in the same order on every run. The
    // spaxels off the disk take little time: chunks are handed out as
    // threads become free.
    const int size_z = gbkfit::gmodel_smdisk_size_z(a, g);
    #pragma omp parallel for collapse(2) schedule(dynamic, 16)
    for(int y = 0; y < g.spat_size[1]; ++y) {
    for(int x = 0; x < g.spat_size[0]; ++x) {
    for(int z = 0; z < size_z; ++z) {

    gbkfit::gmodel_smdisk_evaluate_spaxel<
            add<T>, HasOpacity, HasFields, HasLineOpacity, FullKinematics>(
                    x, y, z, a, g, f);

    }
    }
    }
}

template<typename T, bool HasOpacity, bool HasFields, bool HasLineOpacity>
void
gmodel_smcone_evaluate(
        const ConeArgs<T>& a, const GridArgs<T>& g, const FieldsArgs<T>& f)
{
    // Parallelization: per 2d spatial position (see gmodel_smdisk_evaluate)
    #pragma omp parallel for collapse(2) schedule(dynamic, 16)
    for(int y = 0; y < g.spat_size[1]; ++y) {
    for(int x = 0; x < g.spat_size[0]; ++x) {
    for(int z = 0; z < g.spat_size[2]; ++z) {

    gbkfit::gmodel_smcone_evaluate_voxel<
            add<T>, HasOpacity, HasFields, HasLineOpacity>(x, y, z, a, g, f);

    }
    }
    }
}

template<
        typename T, bool HasOpacity, bool HasFields, bool HasLineOpacity,
        bool HasPieces>
void
gmodel_smspheroid_evaluate(
        const SpheroidArgs<T>& a, const GridArgs<T>& g, const FieldsArgs<T>& f)
{
    // Parallelization: per 2d spatial position (see gmodel_smdisk_evaluate)
    #pragma omp parallel for collapse(2) schedule(dynamic, 16)
    for(int y = 0; y < g.spat_size[1]; ++y) {
    for(int x = 0; x < g.spat_size[0]; ++x) {
    for(int z = 0; z < g.spat_size[2]; ++z) {

    gbkfit::gmodel_smspheroid_evaluate_voxel<
            add<T>, HasOpacity, HasFields, HasLineOpacity, HasPieces>(
            x, y, z, a, g, f);

    }
    }
    }
}

template<typename T, bool HasPieces>
void
gmodel_smspheroid_evaluate_projected(
        const SpheroidArgs<T>& a, const GridArgs<T>& g)
{
    // Parallelization: per 2d spatial position
    #pragma omp parallel for collapse(2) schedule(dynamic, 16)
    for(int y = 0; y < g.spat_size[1]; ++y) {
    for(int x = 0; x < g.spat_size[0]; ++x) {

    gbkfit::gmodel_smspheroid_evaluate_pixel<add<T>, HasPieces>(x, y, a, g);

    }
    }
}

template<typename T> void
gmodel_opacity_accumulate(int size_x, int size_y, int size_z, T* opacity)
{
    // Parallelization: per 2d spatial position
    #pragma omp parallel for collapse(2)
    for (int y = 0; y < size_y; ++y) {
    for (int x = 0; x < size_x; ++x) {

    gbkfit::gmodel_opacity_accumulate(x, y, size_x, size_y, size_z, opacity);

    }
    }
}

template<typename T, bool HasLineOpacity> void
gmodel_transfer_march(const TransferArgs<T>& a)
{
    // Parallelization: per 2d spatial position. Each thread adds the light
    // of the channels of the line of sight of its spaxel to a spectrum of
    // its own, then to the output. Then the dust of the slab, if any, is
    // added to that in front of it.
    #pragma omp parallel
    {
    std::vector<T> spectrum(a.spec_size);
    std::vector<T> tau(HasLineOpacity ? a.spec_size : 0);
    std::vector<T> dk(HasLineOpacity ? a.spec_size : 0);

    #pragma omp for collapse(2) schedule(dynamic, 16)
    for (int y = 0; y < a.spat_size[1]; ++y) {
    for (int x = 0; x < a.spat_size[0]; ++x) {

    std::fill(spectrum.begin(), spectrum.end(), T{0});
    gbkfit::gmodel_transfer_march<HasLineOpacity>(
            x, y, 0, a.spec_size, a, spectrum.data(), tau.data(), dk.data());
    gbkfit::gmodel_transfer_add_light(
            x, y, 0, a.spec_size, a, spectrum.data());

    }
    }

    if (a.opacity)
    {
    #pragma omp for collapse(2)
    for (int y = 0; y < a.spat_size[1]; ++y) {
    for (int x = 0; x < a.spat_size[0]; ++x) {

    gbkfit::gmodel_transfer_opacity_front(x, y, a);

    }
    }
    }
    }
}

template<typename T> void
gmodel_transfer_transmission(
        int nx, int ny, int nrows, int nopacity,
        const T* opacity_front, const T* ratios, const T* tau, T* out)
{
    // Parallelization: per 3d position in out
    #pragma omp parallel for collapse(3)
    for (int r = 0; r < nrows; ++r) {
    for (int y = 0; y < ny; ++y) {
    for (int x = 0; x < nx; ++x) {

    gbkfit::gmodel_transfer_transmission(
            x, y, r, nx, ny, nopacity, opacity_front, ratios, tau, out);

    }
    }
    }
}

template<typename T> void
gmodel_disk_traits_evaluate(const DiskTraitsArgs<T>& a)
{
    // Parallelization: per point
    #pragma omp parallel for
    for(int j = 0; j < a.npoints; ++j)
    {
        gbkfit::gmodel_disk_traits_point(j, a);
    }
}

template<typename T> void
objective_residual(
        const T* obs_d, const T* obs_e, const T* obs_m,
        const T* mdl_d, const T* mdl_w,
        int size, T weight, T missing, T limit, T limit_error,
        T scale, T jitter, T* res)
{
    #pragma omp parallel for
    for(int i = 0; i < size; ++i) {

        gbkfit::objective_residual(
                i,
                obs_d, obs_e, obs_m,
                mdl_d, mdl_w,
                size, weight, missing, limit, limit_error,
                scale, jitter, res);

    }
}

// The square of the noise residual of a data item (see
// gbkfit::objective_noise_term), accumulated in double precision
template<typename T> void
objective_noise_sum(
        const T* obs_e, const T* obs_m,
        const T* mdl_d, const T* mdl_w,
        int size, T weight, T scale, T jitter, T scale_minimum, double* sum)
{
    double sum_ = 0;
    #pragma omp parallel for reduction(+:sum_)
    for(int i = 0; i < size; ++i) {

        sum_ += gbkfit::objective_noise_term(
                i,
                obs_e, obs_m,
                mdl_d, mdl_w,
                weight, scale, jitter, scale_minimum);

    }
    sum[0] = sum_;
}

template<typename T> void
objective_residual_sum(
        const T* residual, int size, bool squared, double* sum)
{
    // Accumulate in double precision: a cube can have millions of terms
    double sum_ = 0;
    #pragma omp parallel for reduction(+:sum_)
    for(int i = 0; i < size; ++i) {

    const double r = residual[i];
    sum_ += squared ? r * r : std::abs(r);

    }
    sum[0] = sum_;
}

// The sums of each spectrum (of nouter * ninner, each of nchannels: the
// value of channel c of spectrum s = o * ninner + i at (o * nchannels +
// c) * ninner + i) that its amplitude takes (see
// gbkfit::objective_amplitude_terms). Each thread sums a block of the
// spectra of one o channel by channel, reading the values of each
// channel of the block in order (where the spectra are along the first
// axis, nouter = 1; along the last, ninner = 1 and a block is a
// spectrum).
template<typename T> void
objective_amplitude_sums(
        const T* obs_d, const T* obs_e, const T* obs_m,
        const T* mdl_d, const T* mdl_w,
        T scale, T jitter, int nouter, int nchannels, int ninner,
        double* a, double* b)
{
    constexpr int BLOCK = 256;
    const int nblocks = (ninner + BLOCK - 1) / BLOCK;
    #pragma omp parallel for
    for(int task = 0; task < nouter * nblocks; ++task) {

        const int o = task / nblocks;
        const int i0 = (task % nblocks) * BLOCK;
        const int n = std::min(BLOCK, ninner - i0);
        double sum_a[BLOCK] = {}, sum_b[BLOCK] = {};
        for (int c = 0; c < nchannels; ++c) {
            const long long first =
                    ((long long)o * nchannels + c) * ninner + i0;
            for (int k = 0; k < n; ++k) {
                gbkfit::objective_amplitude_terms(
                        first + k,
                        obs_d, obs_e, obs_m,
                        mdl_d, mdl_w,
                        scale, jitter, sum_a[k], sum_b[k]);
            }
        }
        const long long s0 = (long long)o * ninner + i0;
        for (int k = 0; k < n; ++k) {
            a[s0 + k] = sum_a[k];
            b[s0 + k] = sum_b[k];
        }

    }
}

// The potential and the force at each of n points (see
// gbkfit::orbits_potential_point)
template<typename T> void
orbits_potential(
        const PotentialArgs<T>& p, int n, const T* points,
        T* potential, T* forces)
{
    #pragma omp parallel for
    for(int i = 0; i < n; ++i) {

        gbkfit::orbits_potential_point(i, p, points, potential, forces);

    }
}

// Integrate and record the orbits (see gbkfit::OrbitArgs), a chunk at a
// time: each orbit integrated by one thread, its samples kept (see
// gbkfit::orbits_trajectory), then recorded by one thread (see
// gbkfit::orbits_record_orbit); their times differ, so they are handed
// out one by one; they add to the spectra atomically
template<typename T> void
orbits_integrate(const OrbitArgs<T>& a)
{
    for (int first = 0; first < a.norbits; first += a.nchunk) {
        const int last = std::min(first + a.nchunk, a.norbits);

        // (none if the samples are those of the last integration)
        #pragma omp parallel for schedule(dynamic)
        for (int k = first; k < (a.record_only ? first : last); ++k) {
            gbkfit::orbits_trajectory(
                    k, a, a.samples + 6LL * a.nsamples * (k - first));
        }

        #pragma omp parallel for schedule(dynamic)
        for (int k = first; k < last; ++k) {
            gbkfit::orbits_record_orbit<atomic_add<T>>(
                    k, a, a.samples + 6LL * a.nsamples * (k - first));
        }
    }
}

} // namespace gbkfit::host::kernels

namespace gbkfit::host {

// The kernels of the host module, with the interface of the kernel
// wrapper of the cuda module (gbkfit::cuda::Wrapper)
template<typename T>
struct Wrapper
{
    // (the host is one device)
    struct DeviceScope
    {
        explicit DeviceScope(int) {}
    };

    static void
    dmodel_dcube_downscale(auto... args) {
        kernels::dmodel_dcube_downscale<T>(args...);
    }

    static void
    dmodel_mmaps_moments(auto... args) {
        kernels::dmodel_mmaps_moments<T>(args...);
    }

    static void
    dmodel_mmaps_gaussian(bool hermite, auto... args) {
        if (hermite)
            kernels::dmodel_mmaps_gaussian<true, T>(args...);
        else
            kernels::dmodel_mmaps_gaussian<false, T>(args...);
    }

    static void
    dmodel_dcube_convolve_z(auto... args) {
        kernels::dmodel_dcube_convolve_z<T>(args...);
    }

    static void
    dmodel_lens_composite(auto... args) {
        kernels::dmodel_lens_composite<T>(args...);
    }

    static void
    dmodel_regions_sum(auto... args) {
        kernels::dmodel_regions_sum<T>(args...);
    }

    static void
    lens_elliptical_deflection(auto... args) {
        kernels::lens_elliptical_deflection<T>(args...);
    }

    static void
    lens_band_deflection(auto... args) {
        kernels::lens_band_deflection<T>(args...);
    }

    // (the kernels of the fields of disks with line opacity and without, of
    // disks dimmed by opacity, and of the others, each of the full
    // kinematics and not (see gmodel_disk_full_kinematics), with the
    // velocity as a vector and without it: see
    // gmodel_mcdisk_evaluate_cloud)
    static void
    gmodel_mcdisk_evaluate(
            const DiskArgs<T>& a, const GridArgs<T>& g,
            const MCDiskArgs<T>& mc, const FieldsArgs<T>& f) {
        const bool full = gbkfit::gmodel_disk_full_kinematics(a);
        if (full && g.vvec_cmp)
            mcdisk_evaluate<true, true>(a, g, mc, f);
        else if (full)
            mcdisk_evaluate<true, false>(a, g, mc, f);
        else if (g.vvec_cmp)
            mcdisk_evaluate<false, true>(a, g, mc, f);
        else
            mcdisk_evaluate<false, false>(a, g, mc, f);
    }

    template<bool FullKinematics, bool HasVectors> static void
    mcdisk_evaluate(
            const DiskArgs<T>& a, const GridArgs<T>& g,
            const MCDiskArgs<T>& mc, const FieldsArgs<T>& f) {
        namespace k = kernels;
        constexpr bool A = FullKinematics;
        constexpr bool V = HasVectors;
        if (f.fields && a.opt.uids)
            k::gmodel_mcdisk_evaluate<T, false, true, true, A, V>(
                    a, g, mc, f);
        else if (f.fields)
            k::gmodel_mcdisk_evaluate<T, false, true, false, A, V>(
                    a, g, mc, f);
        else if (g.opacity)
            k::gmodel_mcdisk_evaluate<T, true, false, false, A, V>(
                    a, g, mc, f);
        else
            k::gmodel_mcdisk_evaluate<T, false, false, false, A, V>(
                    a, g, mc, f);
    }

    static void
    gmodel_smdisk_evaluate(
            const DiskArgs<T>& a, const GridArgs<T>& g,
            const FieldsArgs<T>& f) {
        if (gbkfit::gmodel_disk_full_kinematics(a))
            smdisk_evaluate<true>(a, g, f);
        else
            smdisk_evaluate<false>(a, g, f);
    }

    template<bool FullKinematics> static void
    smdisk_evaluate(
            const DiskArgs<T>& a, const GridArgs<T>& g,
            const FieldsArgs<T>& f) {
        namespace k = kernels;
        constexpr bool A = FullKinematics;
        if (f.fields && a.opt.uids)
            k::gmodel_smdisk_evaluate<T, false, true, true, A>(a, g, f);
        else if (f.fields)
            k::gmodel_smdisk_evaluate<T, false, true, false, A>(a, g, f);
        else if (g.opacity)
            k::gmodel_smdisk_evaluate<T, true, false, false, A>(a, g, f);
        else
            k::gmodel_smdisk_evaluate<T, false, false, false, A>(a, g, f);
    }

    // (the kernels of the fields with line opacity and without, of cones
    // dimmed by opacity, and of the others)
    static void
    gmodel_smcone_evaluate(
            const ConeArgs<T>& a, const GridArgs<T>& g,
            const FieldsArgs<T>& f) {
        namespace k = kernels;
        if (f.fields && a.opt.uids)
            k::gmodel_smcone_evaluate<T, false, true, true>(a, g, f);
        else if (f.fields)
            k::gmodel_smcone_evaluate<T, false, true, false>(a, g, f);
        else if (g.opacity)
            k::gmodel_smcone_evaluate<T, true, false, false>(a, g, f);
        else
            k::gmodel_smcone_evaluate<T, false, false, false>(a, g, f);
    }

    // (the kernel of the projection, and on voxels, the kernels of the
    // fields with line opacity and without, of spheroids dimmed by
    // opacity, and of the others; each of a density of pieces or not)
    static void
    gmodel_smspheroid_evaluate(
            const SpheroidArgs<T>& a, const GridArgs<T>& g,
            const FieldsArgs<T>& f) {
        if (a.npieces)
            evaluate_spheroid<true>(a, g, f);
        else
            evaluate_spheroid<false>(a, g, f);
    }

    template<bool HasPieces> static void
    evaluate_spheroid(
            const SpheroidArgs<T>& a, const GridArgs<T>& g,
            const FieldsArgs<T>& f) {
        namespace k = kernels;
        if (a.projected)
            k::gmodel_smspheroid_evaluate_projected<T, HasPieces>(a, g);
        else if (f.fields && a.opt.uids)
            k::gmodel_smspheroid_evaluate<T, false, true, true, HasPieces>(
                    a, g, f);
        else if (f.fields)
            k::gmodel_smspheroid_evaluate<T, false, true, false, HasPieces>(
                    a, g, f);
        else if (g.opacity)
            k::gmodel_smspheroid_evaluate<T, true, false, false, HasPieces>(
                    a, g, f);
        else
            k::gmodel_smspheroid_evaluate<T, false, false, false, HasPieces>(
                    a, g, f);
    }

    static void
    gmodel_opacity_accumulate(auto... args) {
        kernels::gmodel_opacity_accumulate<T>(args...);
    }

    // (the march of line opacity, and of dust only)
    static void
    gmodel_transfer_march(const TransferArgs<T>& a) {
        if (a.tau)
            kernels::gmodel_transfer_march<T, true>(a);
        else
            kernels::gmodel_transfer_march<T, false>(a);
    }

    static void
    gmodel_transfer_transmission(auto... args) {
        kernels::gmodel_transfer_transmission<T>(args...);
    }

    static void
    gmodel_disk_traits_evaluate(const DiskTraitsArgs<T>& a) {
        kernels::gmodel_disk_traits_evaluate<T>(a);
    }

    static void
    objective_residual(auto... args) {
        kernels::objective_residual<T>(args...);
    }

    static void
    objective_residual_sum(auto... args) {
        kernels::objective_residual_sum<T>(args...);
    }

    static void
    objective_amplitude_sums(auto... args) {
        kernels::objective_amplitude_sums<T>(args...);
    }

    static void
    objective_noise_sum(auto... args) {
        kernels::objective_noise_sum<T>(args...);
    }

    static void
    orbits_potential(auto... args) {
        kernels::orbits_potential<T>(args...);
    }

    static void
    orbits_integrate(const OrbitArgs<T>& a) {
        kernels::orbits_integrate<T>(a);
    }
};

} // namespace gbkfit::host
