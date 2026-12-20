"""
Analysis tools: measurements of maps that need no model of the galaxy
(e.g. of the data, the models or the residuals of a fit), on regular
maps or on bins: the asymmetry about the axes of a galaxy, its global
kinematic position angle, kinemetry, its pattern speed, and its
position-velocity diagrams with the rotation traced on them; and the
structure function of maps (e.g. of residuals). The moment maps of
spectral cubes are those of gbkfit.moments (see moment_maps); the
diagnostics of fits, those of gbkfit.fitting.
"""

from . import asymmetry, kinematics, pv, structure
from .asymmetry import *
from .kinematics import *
from .pv import *
from .structure import *


__all__ = []
__all__ += asymmetry.__all__
__all__ += kinematics.__all__
__all__ += pv.__all__
__all__ += structure.__all__
