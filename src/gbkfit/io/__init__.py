"""
The files of data: their arrays, read in the orientation of the model
with its world coordinates, whatever the format of their files (FITS, or
ASDF; see formats), with their errors and mask (see read_arrays) and
their beam (see header_beam); the HDUs of FITS files described from
their headers alone (see describe_fits); the visibilities of measurement
sets (see read_measurement_set); data written as FITS files; and tables
(see read_table).
"""

from . import (
    arrays, beams, coords, describe, formats, headers, measurement_sets,
    orientation, references, spectral, statements, tables, writing)
from .arrays import *
from .beams import *
from .coords import *
from .describe import *
from .formats import *
from .headers import *
from .measurement_sets import *
from .orientation import *
from .references import *
from .spectral import *
from .statements import *
from .tables import *
from .writing import *


__all__ = []
__all__ += arrays.__all__
__all__ += beams.__all__
__all__ += coords.__all__
__all__ += describe.__all__
__all__ += formats.__all__
__all__ += headers.__all__
__all__ += measurement_sets.__all__
__all__ += orientation.__all__
__all__ += references.__all__
__all__ += spectral.__all__
__all__ += statements.__all__
__all__ += tables.__all__
__all__ += writing.__all__
