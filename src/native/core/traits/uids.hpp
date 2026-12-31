#pragma once

// The uids of the traits

namespace gbkfit {

// The uids of the traits. The shapes that the polar traits of several
// families share (see p_trait_shape) have one uid in every family: the
// radial profiles (1-50), the mixtures of blobs (51-100) and the
// node-wise shapes (101-200); so do the factors that the velocity and the
// dispersion height traits share (see h_factor). The traits of one family
// alone have uids from 201, apart from the shapes, so that the switch of a
// family can take its own traits and the shapes together. The same as
// traits/shapes.py and the module of each family.

// The shapes of the polar traits
constexpr int PT_UID_UNIFORM = 1;
constexpr int PT_UID_EXP = 2;
constexpr int PT_UID_GAUSS = 3;
constexpr int PT_UID_GGAUSS = 4;
constexpr int PT_UID_LORENTZ = 5;
constexpr int PT_UID_MOFFAT = 6;
constexpr int PT_UID_SECH2 = 7;
constexpr int PT_UID_BROKEN_EXP = 8;
constexpr int PT_UID_CORE_SERSIC = 9;
constexpr int PT_UID_GAUSS_RING = 10;
constexpr int PT_UID_FERRERS = 11;
constexpr int PT_UID_MIXTURE_EXP = 51;
constexpr int PT_UID_MIXTURE_GAUSS = 52;
constexpr int PT_UID_MIXTURE_GGAUSS = 53;
constexpr int PT_UID_MIXTURE_MOFFAT = 54;
constexpr int PT_UID_NW_UNIFORM = 101;
constexpr int PT_UID_NW_HARMONIC = 102;
constexpr int PT_UID_NW_DISTORTION = 103;

// The factors of the height traits
constexpr int HT_UID_ONE = 1;
constexpr int HT_UID_LINEAR = 2;
constexpr int HT_UID_EXP = 3;
constexpr int HT_UID_GAUSS = 4;

// Density polar traits of their own
constexpr int RPT_UID_SPIRAL = 201;
constexpr int RPT_UID_MAP = 202;

// Velocity polar traits of their own: the shapes of their speeds
constexpr int VPT_UID_ARCTAN = 201;
constexpr int VPT_UID_BOISSIER = 202;
constexpr int VPT_UID_EPINAT = 203;
constexpr int VPT_UID_LRAMP = 204;
constexpr int VPT_UID_TANH = 205;
constexpr int VPT_UID_POLYEX = 206;
constexpr int VPT_UID_RIX = 207;
constexpr int VPT_UID_COURTEAU = 208;
constexpr int VPT_UID_BRANDT = 209;
constexpr int VPT_UID_ISO = 210;
constexpr int VPT_UID_NFW = 211;
constexpr int VPT_UID_WEDGE = 212;
constexpr int VPT_UID_BAR = 213;
constexpr int VPT_UID_NW_BAR = 214;
constexpr int VPT_UID_SPIRAL = 215;
constexpr int VPT_UID_TABLE = 216;

// Velocity polar traits: the directions of their speeds
constexpr int VPT_DIRECTION_TAN = 1;
constexpr int VPT_DIRECTION_RAD = 2;
constexpr int VPT_DIRECTION_VER = 3;
constexpr int VPT_DIRECTION_LOS = 4;
constexpr int VPT_DIRECTION_OUT = 5;
constexpr int VPT_DIRECTION_PLANE = 6;
constexpr int VPT_DIRECTION_AWAY = 7;

// Velocity height traits of their own
constexpr int VHT_UID_MASS = 201;

// Dispersion polar traits: the directions of their dispersions (an
// isotropic trait adds to every direction; see gmodel_disk_dispersion)
constexpr int DPT_DIRECTION_ISO = 0;
constexpr int DPT_DIRECTION_RAD = 1;
constexpr int DPT_DIRECTION_TAN = 2;
constexpr int DPT_DIRECTION_VER = 3;
constexpr int DPT_DIRECTION_ALONG = 4;
constexpr int DPT_DIRECTION_ACROSS = 5;

// The density height traits and the selection polar traits, which share
// no shapes, have uids of their own (their switches take no others)
constexpr int RHT_UID_UNIFORM = 1;
constexpr int RHT_UID_EXP = 2;
constexpr int RHT_UID_GAUSS = 3;
constexpr int RHT_UID_GGAUSS = 4;
constexpr int RHT_UID_LORENTZ = 5;
constexpr int RHT_UID_MOFFAT = 6;
constexpr int RHT_UID_SECH2 = 7;
constexpr int RHT_UID_TABLE = 8;
constexpr int SPT_UID_AZRANGE = 1;
constexpr int SPT_UID_RRANGE = 2;
constexpr int SPT_UID_NW_AZRANGE = 101;

} // namespace gbkfit
