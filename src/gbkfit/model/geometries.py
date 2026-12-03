"""
The geometric parameters of the components of galaxies, and of their
mass: their centre, orientation and systemic velocity, each its own
(components that share them, and the mass, tie them in the parameter
space).
"""

from typing import Any

from gbkfit.params import ParamDesc, ParamScalarDesc, ParamVectorDesc


__all__ = [
    'GEOMETRY_PARAMS',
    'GEOMETRY_UNITS',
    'geometry_pdesc'
]


# The geometric parameters of the components, and the warp that makes
# each of them node-wise (one value for each ring): loose (the centre
# and the systemic velocity) or tilted (the position angle and the
# inclination)
GEOMETRY_PARAMS = dict(
    vsys='loose',
    xpos='loose',
    ypos='loose',
    posa='tilted',
    incl='tilted')

# The units of the geometric parameters of the components
GEOMETRY_UNITS = dict(
    vsys='km/s',
    xpos='arcsec',
    ypos='arcsec',
    posa='deg',
    incl='deg')
# and their typical values (see ParamDesc): at the centre, inclined
_DEFAULTS = dict(vsys=0, xpos=0, ypos=0, posa=0, incl=45)
# and their titles and descriptions (see ParamDesc)
_TITLES = dict(
    vsys='Systemic velocity',
    xpos='Centre (x)',
    ypos='Centre (y)',
    posa='Position angle',
    incl='Inclination')
_DESCS = dict(
    vsys="the line-of-sight velocity of the centre",
    xpos="the x coordinate of the centre on the sky (of a cone, its apex)",
    ypos="the y coordinate of the centre on the sky (of a cone, its apex)",
    posa="the position angle of the major axis, from north through east",
    incl="the angle of the spin axis from the line of sight (0: face-on)")


def geometry_pdesc(
        name: str, nnodes: int | None = None, desc: str | None = None
) -> ParamDesc:
    """
    Return the description of a geometric parameter
    (see GEOMETRY_UNITS): a scalar, or node-wise (one value for each of
    nnodes rings) if nnodes is given, of the description of a component,
    or the one given (e.g. of the centre of the mass). The position
    angle repeats every 360 degrees.

    Parameters
    ----------
    name : str
        The parameter (e.g. 'posa').
    nnodes : int, optional
        The number of rings, if node-wise.
    desc : str, optional
        Its description, if not that of a component.

    Returns
    -------
    ParamDesc
        The description.
    """
    title, desc = _TITLES[name], _DESCS[name] if desc is None else desc
    options: dict[str, Any] = dict(
        unit=GEOMETRY_UNITS[name], default=_DEFAULTS[name],
        period=360 if name == 'posa' else None)
    if nnodes is None:
        return ParamScalarDesc(title=title, desc=desc, **options)
    return ParamVectorDesc(nnodes, title=title, desc=desc, **options)
