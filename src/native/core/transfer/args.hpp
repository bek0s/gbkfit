#pragma once

#include "core/constants.hpp"

namespace gbkfit {

// An emitter of the march of radiative transfer (see
// gmodel_transfer_march): its fields (see FieldsArgs::fields), those of a
// volume (j, v and s: planes of the slab) or of a layer (j, v, s and the
// position along the depth axis, in voxels: images); its lines (the
// offset, scale and flux of each, see GridArgs::lines), or in an image
// one row whose flux is that of its light; and a row of the ratios of the
// cubes of opacity for each line (see GridArgs::opacity_ratios). A volume
// with line opacity has, after s, a field of each line l: its light times
// the coefficient of the line (see DiskArgs::opt), whose line, times the
// flux of the line, is its optical depth.
template<typename T>
struct TransferEmitter
{
    bool layer = false;
    bool line_opacity = false;
    const T* fields = nullptr;
    int nlines = 0;
    const T* lines = nullptr;
    const T* opacity_ratios = nullptr;
};

// Everything the march needs. Plain data, so that it can be passed by
// value to a cuda kernel.
template<typename T>
struct TransferArgs
{
    // The x and y axes of the grid, and the slab that is marched:
    // spat_size[2] planes from the plane slab_zero of a depth axis of
    // depth_size planes. A layer outside the axis is at its near or far
    // end (see gmodel_optical_depth).
    int spat_size[3] = {0, 0, 0};
    int slab_zero = 0;
    int depth_size = 0;

    // The spectral axis of the march: that of out, or with line opacity,
    // subchannels sub-channels of each of its channels (spec_size,
    // spec_step and spec_zero are then those of the sub-channels), whose
    // mean is the light of the channel (see gmodel_transfer_add_light).
    // That of an image has one channel, where the light of each emitter
    // is flat.
    bool image = false;
    int subchannels = 1;
    int spec_size = 0;
    T spec_step = 0;
    T spec_zero = 0;

    int nemitters = 0;
    TransferEmitter<T> emitters[TRANSFER_EMITTER_NUM_MAX];

    // The dust: nopacity cubes of the slab with the optical depth of each
    // voxel (at V, or at the wavelength of the observation: see the ratios
    // of the emitters), or none if the slab has no dust of its own (behind
    // the dust of galaxies marched before), and nopacity images with the
    // optical depth in front of the slab (see
    // gmodel_transfer_opacity_front)
    int nopacity = 0;
    const T* opacity = nullptr;
    T* opacity_front = nullptr;

    // With line opacity (an emitter with line_opacity): the optical depth
    // of the lines in front of the slab, at each channel of the march of
    // each spaxel (spec_size images), which the march adds the slab to
    // (zero before the first slab)
    T* tau = nullptr;

    // The image or spectral cube (spec_size / subchannels channels), which
    // the light adds to
    T* out = nullptr;
};

// The transmission of the whole line of sight of each spaxel of a march,
// after its last slab, for the light from behind it, into out (nrows
// images of nx by ny pixels): a row for each channel of the march, or with
// line opacity, for each sub-channel. The dust is that of nopacity cubes
// of opacity, of the optical depth opacity_front (an image for each) times
// the ratio of the wavelength of the row to that of the cube (ratios, a
// column for each cube), and the lines have the optical depth tau at each
// row; opacity_front and ratios are null without dust, and tau without
// line opacity. Plain data, so that it can be passed by value to a cuda
// kernel.
template<typename T>
struct TransmissionArgs
{
    int nx = 0;
    int ny = 0;
    int nrows = 0;
    int nopacity = 0;
    const T* opacity_front = nullptr;
    const T* ratios = nullptr;
    const T* tau = nullptr;
    T* out = nullptr;
};

} // namespace gbkfit
