#pragma once

#include "core/components/cone_args.hpp"
#include "core/components/disk_args.hpp"
#include "core/components/spheroid_args.hpp"
#include "core/transfer/args.hpp"

namespace gbkfit::cuda {

// The kernels of the models of galaxies (see gbkfit/gmodel)
template<typename T>
struct GModelWrapper
{
    static void
    gmodel_mcdisk_evaluate(
            const DiskArgs<T>& a, const GridArgs<T>& g,
            const MCDiskArgs<T>& mc, const FieldsArgs<T>& f);

    static void
    gmodel_smdisk_evaluate(
            const DiskArgs<T>& a, const GridArgs<T>& g,
            const FieldsArgs<T>& f);

    static void
    gmodel_smcone_evaluate(
            const ConeArgs<T>& a, const GridArgs<T>& g,
            const FieldsArgs<T>& f);

    static void
    gmodel_smspheroid_evaluate(
            const SpheroidArgs<T>& a, const GridArgs<T>& g,
            const FieldsArgs<T>& f);

    static void
    gmodel_opacity_accumulate(int size_x, int size_y, int size_z, T* opacity);

    static void
    gmodel_transfer_march(const TransferArgs<T>& a);

    static void
    gmodel_transfer_transmission(
            int nx, int ny, int nrows, int nopacity,
            const T* opacity_front, const T* ratios, const T* tau, T* out);

    static void
    gmodel_disk_traits_evaluate(const DiskTraitsArgs<T>& a);
};

} // namespace gbkfit::cuda
