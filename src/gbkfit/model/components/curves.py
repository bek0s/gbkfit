"""
The curves of the radius (see math.curves) that the traits of disks and
cones and the light profiles of spheroids and bars share: their
parameters but the amplitude, and the curve at the values of those.
"""

from collections.abc import Mapping

import numpy.typing as npt

from gbkfit.math.curves import BrokenExponential, CoreSersic, Ferrers
from gbkfit.params import ModelEvaluationError, ParamDesc
from gbkfit.params.pdescs import ParamScalarDesc


def broken_exponential_pdescs() -> dict[str, ParamDesc]:
    """
    Return the parameters of a broken exponential, but its amplitude at
    the centre (see math.curves.BrokenExponential).
    """
    return dict(
        s1=_length(
            'Inner scale length', "the scale length within the break", 3),
        s2=_length(
            'Outer scale length', "the scale length beyond the break", 1),
        rb=_length(
            'Break radius', "the radius where the scale length changes", 5),
        w=_length(
            'Break width', "the width over which the scale length changes",
            0.5))


def core_sersic_pdescs() -> dict[str, ParamDesc]:
    """
    Return the parameters of a core-Sersic profile, but its amplitude at
    the break radius (see math.curves.CoreSersic).
    """
    return dict(
        re=_length(
            'Effective radius',
            "the effective radius of the Sersic profile outside the core", 5),
        n=ParamScalarDesc(
            title='Sersic index',
            desc="the index of the Sersic profile outside the core",
            min=0.5, max=12, unit='', default=4),
        rb=_length(
            'Break radius',
            "the radius of the core, where the Sersic profile starts", 1),
        g=ParamScalarDesc(
            title='Inner slope',
            desc="the slope of the core, r^-g: 0 is flat", min=0, max=1,
            unit='', default=0),
        b=ParamScalarDesc(
            title='Break sharpness',
            desc="how sharply the core changes to the Sersic profile",
            min=0, min_exclusive=True, unit='', default=5))


def ferrers_pdescs() -> dict[str, ParamDesc]:
    """
    Return the parameters of a Ferrers profile, but its amplitude at the
    centre (see math.curves.Ferrers).
    """
    return dict(
        rout=_length('End radius', "the radius where the profile ends", 5),
        b=ParamScalarDesc(
            title='Edge exponent',
            desc="the power of the fall to the end radius: the smaller, the "
                 "flatter and the sharper", min=0.5, unit='', default=2))


def broken_exponential(
        params: Mapping[str, npt.ArrayLike], unit: float = 1.0
) -> BrokenExponential:
    """
    Return the broken exponential of the values of its parameters
    (see broken_exponential_pdescs), of the radius in the given unit.

    Raises
    ------
    ModelEvaluationError
        If a length is not greater than zero.
    """
    s1, s2, rb, w = _positive(params, 's1', 's2', 'rb', 'w')
    return BrokenExponential(s1 / unit, s2 / unit, rb / unit, w / unit)


def core_sersic(
        params: Mapping[str, npt.ArrayLike], unit: float = 1.0
) -> CoreSersic:
    """
    Return the core-Sersic profile of the values of its parameters
    (see core_sersic_pdescs), of the radius in the given unit.

    Raises
    ------
    ModelEvaluationError
        If a length, the index or the sharpness is not greater than
        zero.
    """
    re, n, rb, b = _positive(params, 're', 'n', 'rb', 'b')
    return CoreSersic(re / unit, n, rb / unit, float(params['g']), b)


def ferrers(
        params: Mapping[str, npt.ArrayLike], unit: float = 1.0
) -> Ferrers:
    """
    Return the Ferrers profile of the values of its parameters
    (see ferrers_pdescs), of the radius in the given unit.

    Raises
    ------
    ModelEvaluationError
        If its end radius is not greater than zero, or its exponent less
        than 1/2, of no body.
    """
    rout, b = _positive(params, 'rout', 'b')
    if b < 0.5:
        raise ModelEvaluationError(
            f"the parameter b must be at least 0.5; it is {b:g}")
    return Ferrers(rout / unit, b)


def _length(title: str, desc: str, default: float) -> ParamScalarDesc:
    return ParamScalarDesc(
        title=title, desc=desc, min=0, min_exclusive=True, unit='arcsec',
        default=default)


def _positive(
        params: Mapping[str, npt.ArrayLike], *names: str
) -> list[float]:
    """
    Return the values of the parameters names, checked: a tie can give
    one that is not greater than zero, as their ranges do not.
    """
    values = [float(params[name]) for name in names]
    for name, value in zip(names, values):
        if not value > 0:
            raise ModelEvaluationError(
                f"the parameter {name} must be above 0; it is {value:g}")
    return values
