"""
Configurations: the dicts of options that describe objects.

A configuration describes an object with a dict of options: the
parameters of a constructor of its class, __init__ or a named one
(e.g. from_file; see Serializable.config_constructors). A configuration
with the option 'type' describes an object of one of several classes
(e.g. a component), which is chosen by its type (see Family and
TypedParser). The errors in a configuration have the path to the part
with the error (see ConfigError).

The modules, from the bottom up, then three that need none of them:

    errors        the errors of configurations, at their paths
    problems      the errors and warnings collected; strict mode
    annotations   the annotations of options, and reading them
    serializable  the objects that configurations describe
    families      the families of classes chosen by their type
    parsers       the loaders and dumpers of configurations
    validation    the values of options against their annotations
    options       the options of configurations, and item names
    files         relative paths, and files of data
    values        the values of options, from their forms
    leaves        the files and references a configuration names
    schema        the JSON Schema of configurations

    plain         the plain values of configurations
    text          the text of configurations, YAML and JSON
    yaml_edit     the edits of the YAML text of configurations
    version       the version of the format
"""

from . import (
    annotations, errors, families, files, leaves, options, parsers, plain,
    problems, schema, serializable, text, validation, values, version,
    yaml_edit)
from .annotations import *
from .errors import *
from .families import *
from .files import *
from .leaves import *
from .options import *
from .parsers import *
from .plain import *
from .problems import *
from .schema import *
from .serializable import *
from .text import *
from .validation import *
from .values import *
from .version import *
from .yaml_edit import *


__all__ = []
__all__ += annotations.__all__
__all__ += errors.__all__
__all__ += families.__all__
__all__ += files.__all__
__all__ += leaves.__all__
__all__ += options.__all__
__all__ += parsers.__all__
__all__ += plain.__all__
__all__ += problems.__all__
__all__ += schema.__all__
__all__ += serializable.__all__
__all__ += text.__all__
__all__ += validation.__all__
__all__ += values.__all__
__all__ += version.__all__
__all__ += yaml_edit.__all__
