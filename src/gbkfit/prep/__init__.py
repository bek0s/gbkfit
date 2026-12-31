"""
Data preparation: data read from FITS files made ready for the datasets
of gbkfit (cropped, masked, clipped, in the axis order and direction of
the model, and with velocity spectral axes); masks, the noise of cubes
and the subtraction of their continuum; the binning of maps and cubes
for region datasets (and Voronoi bins of a map to a target
signal-to-noise ratio), and the errors of sums of pixels; the PSFs and
LSFs of instruments (KMOS3D, MUSE, of a resolving power); and the
spectra of the slitlets of JWST NIRSpec.
"""

from . import (
    arrays, binning, kmos3d, masks, muse, nirspec, resolution, sums)
from .arrays import *
from .binning import *
from .kmos3d import *
from .masks import *
from .muse import *
from .nirspec import *
from .resolution import *
from .sums import *


__all__ = []
__all__ += arrays.__all__
__all__ += binning.__all__
__all__ += kmos3d.__all__
__all__ += masks.__all__
__all__ += muse.__all__
__all__ += nirspec.__all__
__all__ += resolution.__all__
__all__ += sums.__all__

