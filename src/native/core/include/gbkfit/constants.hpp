#pragma once

namespace gbkfit {

template<typename T>
constexpr T PI = T{3.14159265358979323846};

template<typename T>
constexpr T DEG_TO_RAD = PI<T> / 180;

template<typename T>
constexpr T RAD_TO_DEG = 180 / PI<T>;

template<typename T>
constexpr T LINE_WIDTH_MULTIPLIER = 5;

// The most traits of a set (e.g. TiRiFiC's 16 velocity terms). The
// kernels sum the traits one at a time, so it costs no memory per pixel
// (only the per-line coefficients of line opacity are in arrays of it).
constexpr int TRAIT_NUM_MAX = 16;

// The most cubes of opacity (one for each extinction law of the dust; see
// GridArgs::opacity) that the disk kernels read
constexpr int OPACITY_NUM_MAX = 4;

// The most emitters that the march of radiative transfer takes (see
// TransferArgs)
constexpr int TRANSFER_EMITTER_NUM_MAX = 16;

// The most sub-channels of a channel that the march of radiative transfer
// takes (see TransferArgs::subchannels)
constexpr int TRANSFER_SUBCHANNEL_NUM_MAX = 64;

} // namespace gbkfit
