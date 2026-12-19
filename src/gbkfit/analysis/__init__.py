"""
Analysis tools: measurements of maps that need no model of the galaxy
(e.g. of the data, the models or the residuals of a fit), on regular
maps or on bins: the asymmetry about the axes of a galaxy, its global
kinematic position angle, kinemetry, its pattern speed, and its
position-velocity diagrams with the rotation traced on them; the
structure function of maps (e.g. of residuals); the information that a
fit gains on its parameters; the predictive accuracy of fits, to compare
models (PSIS-LOO and WAIC); and prior predictive checks. The moment maps
of spectral cubes are those of gbkfit.moments (see moment_maps).
"""

from . import (
    asymmetry, information, kinematics, predictive, pv, structure)
from .asymmetry import *
from .information import *
from .kinematics import *
from .predictive import *
from .pv import *
from .structure import *


__all__ = []
__all__ += asymmetry.__all__
__all__ += information.__all__
__all__ += kinematics.__all__
__all__ += predictive.__all__
__all__ += pv.__all__
__all__ += structure.__all__
