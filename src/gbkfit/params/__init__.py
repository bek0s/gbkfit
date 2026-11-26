"""
The parameters of models: their descriptions, the modes of vector
parameters, the solves of solved elements, the priors of free elements
(and on several parameters), and the space of the parameters of a
configuration, which fixes, ties, frees or solves each of them and
evaluates them, and layers of their configurations (see merge_layers).
"""

from ._cache import *
from ._errors import *
from ._keys import *
from .modes import *
from .pdescs import *
from .priors import *
from .solves import *
from .elements import *
from .properties import *
from .space import *
from ._expressions import (
    Expression, InvalidExpressionError, expression_names)
from .joint_priors import *
from .layers import *
