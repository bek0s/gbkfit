"""
The observations on the sky (see ObservationSky), one kind for each
kind of dataset: images, moment maps and spectral cubes on a grid of
pixels (ObservationPixelBrightness, ObservationPixelMoments,
ObservationPixelSpectra), the moments and spectra of regions
(ObservationRegionMoments, ObservationRegionSpectra), the spectra of
slits (ObservationSlitSpectra), slitless spectra
(ObservationSlitlessSpectra), and interferometric visibilities
(ObservationVisibilities); and what they share: the depth axis of what
they see (see Depth), the scenes they draw, and the weights of pixels
(see Weights). gbkfit.observation exports them too.
"""

from . import (
    base, depth, pixel_brightness, pixel_moments, pixel_spectra,
    region_moments, region_spectra, slit_spectra, slitless_spectra,
    visibilities, weights)
from .base import *
from .depth import *
from .pixel_brightness import *
from .pixel_moments import *
from .pixel_spectra import *
from .region_moments import *
from .region_spectra import *
from .slit_spectra import *
from .slitless_spectra import *
from .visibilities import *
from .weights import *


__all__ = []
__all__ += base.__all__
__all__ += depth.__all__
__all__ += pixel_brightness.__all__
__all__ += pixel_moments.__all__
__all__ += pixel_spectra.__all__
__all__ += region_moments.__all__
__all__ += region_spectra.__all__
__all__ += slit_spectra.__all__
__all__ += slitless_spectra.__all__
__all__ += visibilities.__all__
__all__ += weights.__all__
