"""
The velocity polar traits (vpt): speeds along their directions
(see VPTrait).

References
----------
Brandt J. C., 1960, ApJ 131, 293
Courteau S., 1997, AJ 114, 2402
Epinat B. et al., 2008, MNRAS 388, 500
Giovanelli R., Haynes M. P., 2002, ApJ 571, L107
Navarro J. F., Frenk C. S., White S. D. M., 1996, ApJ 462, 563 (NFW)
Rix H.-W. et al., 1997, MNRAS 285, 779
"""

import abc
from collections.abc import Sequence
from typing import Annotated

import numpy as np
from annotated_types import Ge

from gbkfit.config import check_options
from gbkfit.params.pdescs import ParamDesc, ParamScalarDesc, ParamVectorDesc
from .base import RotationInput, VPTrait, VPTraitPlanar
from .options import (
    SAMPLING_DEFAULT, SAMPLING_TAIL, Direction, Harmonic, Sampling,
    SamplingChoice, VPTDirectionChoice)
from .shapes import PT_UID_NW_HARMONIC, PT_UID_NW_UNIFORM, PT_UID_UNIFORM


__all__ = [
    'VPTraitArctan',
    'VPTraitBar',
    'VPTraitBoissier',
    'VPTraitBrandt',
    'VPTraitCourteau',
    'VPTraitEpinat',
    'VPTraitIso',
    'VPTraitLRamp',
    'VPTraitMass',
    'VPTraitNFW',
    'VPTraitNWBar',
    'VPTraitNWHarmonic',
    'VPTraitNWUniform',
    'VPTraitPolyex',
    'VPTraitRix',
    'VPTraitTanh',
    'VPTraitUniform',
    'VPTraitWedge'
]


# The uids of the velocity polar traits of their own in the native
# kernels (from 201: see shapes for those of the shapes it shares)
VPT_UID_ARCTAN = 201
VPT_UID_BOISSIER = 202
VPT_UID_EPINAT = 203
VPT_UID_LRAMP = 204
VPT_UID_TANH = 205
VPT_UID_POLYEX = 206
VPT_UID_RIX = 207
VPT_UID_COURTEAU = 208
VPT_UID_BRANDT = 209
VPT_UID_ISO = 210
VPT_UID_NFW = 211
VPT_UID_WEDGE = 212
VPT_UID_BAR = 213
VPT_UID_NW_BAR = 214
# 215: the spiral density wave (see spirals)
VPT_UID_TABLE = 216


def _splits_bar(r: np.ndarray, params: dict[str, np.ndarray]) -> np.ndarray:
    """
    Return the azimuths (degrees) at which the azimuthal means split the
    circles of the radii r across a flow along a bar (see VPTraitBar):
    where they cross the edges of its strip, at p - a, p + a,
    p + 180 - a and p + 180 + a (sin(a) = s / (2 r)), or within it, its
    axis (a = 90 degrees), where the flow turns.
    """
    r = np.asarray(r, dtype=float)[:, None]
    p = params['p']
    ratio = np.divide(
        np.abs(params['s']) / 2, r, out=np.full_like(r, np.inf), where=r > 0)
    a = np.rad2deg(np.arcsin(np.minimum(ratio, 1)))
    return np.concatenate((p - a, p + a, p + 180 - a, p + 180 + a), axis=1)


def _radius(title: str, desc: str) -> ParamScalarDesc:
    """
    Return the description of the radius of a profile of a speed (rt,
    arcsec): above 0, as the profiles divide by it.
    """
    return ParamScalarDesc(
        title=title, desc=desc, min=0, min_exclusive=True, unit='arcsec',
        default=1)


class _DirectedVPTrait(VPTrait, abc.ABC):
    """
    A velocity polar trait of a speed along the direction that it takes
    (see VPTrait), its only option.

    Parameters
    ----------
    direction : str
        The direction of its speed: 'tan', 'rad', 'ver', 'away', 'out'
        or 'los' (see the package docstring).
    name : str, optional
        Its name, which prefixes its parameters (see Trait).

    Raises
    ------
    ValueError
        If an option is not valid.
    """

    def __init__(
            self,
            direction: VPTDirectionChoice,
            name: str | None = None
    ):
        check_options(_DirectedVPTrait.__init__, locals())
        super().__init__(Direction(direction), name=name)

    def _speed_pdesc(self, desc: str, default: float = 200) -> ParamDesc:
        """
        Return the description of its speed parameter (see speed), of
        the given description and default (km/s).
        """
        return ParamScalarDesc(
            title=self.speed_title(), desc=desc, unit='km/s',
            default=default)


class VPTraitUniform(_DirectedVPTrait):
    """
    A uniform speed: v (e.g. a flat rotation curve). Its parameter: v,
    the speed.
    """

    @staticmethod
    def type() -> str:
        return 'uniform'

    @staticmethod
    def type_title() -> str:
        return 'Uniform'

    @staticmethod
    def uid() -> int:
        return PT_UID_UNIFORM

    def params_sm(self) -> dict[str, ParamDesc]:
        return {self.speed(): self._speed_pdesc(
            'the speed, the same at every radius')}


class VPTraitArctan(_DirectedVPTrait):
    """
    An arctan profile of the speed: v (2 / pi) atan(r / rt). Its
    parameters: rt, the turnover radius, and v, the asymptotic speed.
    """

    @staticmethod
    def type() -> str:
        return 'arctan'

    @staticmethod
    def type_title() -> str:
        return 'Arctan'

    @staticmethod
    def uid() -> int:
        return VPT_UID_ARCTAN

    def params_sm(self) -> dict[str, ParamDesc]:
        return {
            'rt': _radius('Turnover radius', 'the radius of the turnover'),
            self.speed(): self._speed_pdesc('the asymptotic speed')}


class VPTraitBoissier(_DirectedVPTrait):
    """
    An exponential profile of the speed: v (1 - exp(-r / rt)). Its
    parameters: rt, the scale radius, and v, the asymptotic speed.
    """

    @staticmethod
    def type() -> str:
        return 'boissier'

    @staticmethod
    def type_title() -> str:
        return 'Exponential (Boissier)'

    @staticmethod
    def uid() -> int:
        return VPT_UID_BOISSIER

    def params_sm(self) -> dict[str, ParamDesc]:
        return {
            'rt': _radius('Scale radius', 'the scale radius of the rise'),
            self.speed(): self._speed_pdesc('the asymptotic speed')}


class VPTraitEpinat(_DirectedVPTrait):
    """
    The profile of the rotation curves of Epinat et al. (2008):
    v (r / rt)^g / (1 + (r / rt)^a). Its parameters: rt, the turnover
    radius, v, the speed scale, a, the outer slope, and g, the inner
    slope.
    """

    @staticmethod
    def type() -> str:
        return 'epinat'

    @staticmethod
    def type_title() -> str:
        return 'Epinat et al. (2008)'

    @staticmethod
    def uid() -> int:
        return VPT_UID_EPINAT

    def params_sm(self) -> dict[str, ParamDesc]:
        return {
            'rt': _radius('Turnover radius', 'the radius of the turnover'),
            self.speed(): self._speed_pdesc('the speed scale'),
            'a': ParamScalarDesc(
                title='Outer slope',
                desc='the outer slope: the speed goes as r^(g - a) far out',
                unit='', default=1),
            'g': ParamScalarDesc(
                title='Inner slope',
                desc='the inner slope: the speed goes as r^g near the centre',
                unit='', default=1)}


class VPTraitLRamp(_DirectedVPTrait):
    """
    A speed that rises linearly to v at rt and is flat beyond:
    v min(r / rt, 1). Its parameters: rt and v.
    """

    @staticmethod
    def type() -> str:
        return 'lramp'

    @staticmethod
    def type_title() -> str:
        return 'Linear ramp'

    @staticmethod
    def uid() -> int:
        return VPT_UID_LRAMP

    def params_sm(self) -> dict[str, ParamDesc]:
        return {
            'rt': _radius('Turnover radius', 'the radius where the linear rise ends'),
            self.speed(): self._speed_pdesc('the speed at rt and beyond')}


class VPTraitTanh(_DirectedVPTrait):
    """
    A tanh profile of the speed: v tanh(r / rt). Its parameters: rt, the
    turnover radius, and v, the asymptotic speed.
    """

    @staticmethod
    def type() -> str:
        return 'tanh'

    @staticmethod
    def type_title() -> str:
        return 'Tanh'

    @staticmethod
    def uid() -> int:
        return VPT_UID_TANH

    def params_sm(self) -> dict[str, ParamDesc]:
        return {
            'rt': _radius('Turnover radius', 'the radius of the turnover'),
            self.speed(): self._speed_pdesc('the asymptotic speed')}


class VPTraitPolyex(_DirectedVPTrait):
    """
    The polyex profile of the rotation curves of Giovanelli & Haynes
    (2002): v (1 - exp(-r / rt)) (1 + a r / rt). Its parameters: rt, the
    scale radius, v, the speed scale, and a, the slope of its outer
    part.
    """

    @staticmethod
    def type() -> str:
        return 'polyex'

    @staticmethod
    def type_title() -> str:
        return 'Polyex'

    @staticmethod
    def uid() -> int:
        return VPT_UID_POLYEX

    def params_sm(self) -> dict[str, ParamDesc]:
        return {
            'rt': _radius('Scale radius', 'the scale radius of the inner rise'),
            self.speed(): self._speed_pdesc('the speed scale'),
            'a': ParamScalarDesc(
                title='Outer slope',
                desc='the slope of the outer part, in speed scales per rt',
                unit='', default=0)}


class VPTraitRix(_DirectedVPTrait):
    """
    The profile of the rotation curves of Rix et al. (1997):
    v (1 + r / rt)^b (1 + (r / rt)^-g)^(-1 / g). Its parameters: rt, the
    turnover radius, v, the speed scale, g, the sharpness of the
    turnover, and b, the power law of the profile at large radii.
    """

    @staticmethod
    def type() -> str:
        return 'rix'

    @staticmethod
    def type_title() -> str:
        return 'Rix et al. (1997)'

    @staticmethod
    def uid() -> int:
        return VPT_UID_RIX

    def params_sm(self) -> dict[str, ParamDesc]:
        return {
            'rt': _radius('Turnover radius', 'the radius of the turnover'),
            self.speed(): self._speed_pdesc('the speed scale'),
            'b': ParamScalarDesc(
                title='Outer slope',
                desc='the power law of the speed at large radii', unit='',
                default=0),
            'g': ParamScalarDesc(
                title='Turnover sharpness',
                desc='the sharpness of the turnover',
                min=0, min_exclusive=True, unit='', default=2)}


class VPTraitCourteau(_DirectedVPTrait):
    """
    The profile of the rotation curves of Courteau (1997):
    v (1 + x)^b / (1 + x^g)^(1 / g), with x = rt / r. Its parameters:
    rt, the turnover radius, v, the speed scale, and b and g, its shape.
    """

    @staticmethod
    def type() -> str:
        return 'courteau'

    @staticmethod
    def type_title() -> str:
        return 'Courteau (1997)'

    @staticmethod
    def uid() -> int:
        return VPT_UID_COURTEAU

    def params_sm(self) -> dict[str, ParamDesc]:
        return {
            'rt': _radius('Turnover radius', 'the radius of the turnover'),
            self.speed(): self._speed_pdesc('the speed scale'),
            'b': ParamScalarDesc(
                title='Outer slope',
                desc='the fall (b > 0) or the rise (b < 0) of the speed to '
                     'its scale beyond the turnover', unit='', default=0),
            'g': ParamScalarDesc(
                title='Turnover sharpness',
                desc='the sharpness of the turnover',
                min=0, min_exclusive=True, unit='', default=2)}


class VPTraitBrandt(_DirectedVPTrait):
    """
    The profile of the rotation curves of Brandt (1960), of maximum v at
    the radius rt: v (r / rt) / (1/3 + 2/3 (r / rt)^n)^(3 / (2 n)). Its
    parameters: rt, v and n, the sharpness of the turnover.
    """

    @staticmethod
    def type() -> str:
        return 'brandt'

    @staticmethod
    def type_title() -> str:
        return 'Brandt (1960)'

    @staticmethod
    def uid() -> int:
        return VPT_UID_BRANDT

    def params_sm(self) -> dict[str, ParamDesc]:
        return {
            'rt': _radius('Peak radius', 'the radius of the maximum speed'),
            self.speed(): self._speed_pdesc('the maximum speed, at rt'),
            'n': ParamScalarDesc(
                title='Turnover sharpness',
                desc='the sharpness of the turnover',
                min=0, min_exclusive=True, unit='', default=1)}


class VPTraitIso(_DirectedVPTrait):
    """
    The rotation curve of a pseudo-isothermal sphere of core radius rt
    and asymptotic speed v: v sqrt(1 - (rt / r) atan(r / rt)). Its
    parameters: rt and v.
    """

    @staticmethod
    def type() -> str:
        return 'iso'

    @staticmethod
    def type_title() -> str:
        return 'Pseudo-isothermal sphere'

    @staticmethod
    def uid() -> int:
        return VPT_UID_ISO

    def params_sm(self) -> dict[str, ParamDesc]:
        return {
            'rt': _radius('Core radius', 'the core radius of the sphere'),
            self.speed(): self._speed_pdesc('the asymptotic speed')}


class VPTraitNFW(_DirectedVPTrait):
    """
    The rotation curve of an NFW halo of scale radius rt, of maximum v
    (at 2.163 rt). It is v sqrt(f(r / rt) / f_max), with
    f(u) = (ln(1 + u) - u / (1 + u)) / u. Its parameters: rt and v.
    """

    @staticmethod
    def type() -> str:
        return 'nfw'

    @staticmethod
    def type_title() -> str:
        return 'NFW halo'

    @staticmethod
    def uid() -> int:
        return VPT_UID_NFW

    def params_sm(self) -> dict[str, ParamDesc]:
        return {
            'rt': _radius('Scale radius', 'the scale radius of the halo'),
            self.speed(): self._speed_pdesc('the maximum speed, at 2.163 rt')}


class VPTraitNWUniform(VPTrait):
    """
    A speed given at each ring: v(r). Its parameter: v, node-wise.

    Parameters
    ----------
    direction : str
        The direction of its speed: 'tan', 'rad', 'ver', 'away', 'out'
        or 'los' (see the package docstring).
    sampling : str, optional
        Where the values of its node-wise parameters are given: 'rings',
        at the radii of the rings, or 'subrings', at the rings it is
        evaluated on (see the package docstring).
    name : str, optional
        Its name, which prefixes its parameters (see Trait).

    Raises
    ------
    ValueError
        If an option is not valid.
    """

    @staticmethod
    def type() -> str:
        return 'nw_uniform'

    @staticmethod
    def type_title() -> str:
        return 'Uniform (per ring)'

    @staticmethod
    def uid() -> int:
        return PT_UID_NW_UNIFORM

    def __init__(
            self,
            direction: VPTDirectionChoice,
            sampling: SamplingChoice = SAMPLING_DEFAULT,
            name: str | None = None
    ):
        check_options(VPTraitNWUniform.__init__, locals())
        super().__init__(Direction(direction), Sampling(sampling), name=name)

    def params_rnw(self, nnodes: int) -> dict[str, ParamDesc]:
        return {self.speed(): ParamVectorDesc(
            nnodes, title=self.speed_title(), desc='the speed at each ring',
            unit='km/s', default=200)}


class VPTraitNWHarmonic(VPTrait):
    """
    A harmonic speed: a(r) cos(m (theta - p(r))), of the order m. Its
    parameters, node-wise: a, the amplitude, and p (but for order 0),
    the azimuth of a maximum.

    Parameters
    ----------
    direction : str
        The direction of its speed: 'tan', 'rad', 'ver', 'away', 'out'
        or 'los' (see the package docstring).
    order : int
        The order m of the harmonic: the pattern repeats every 360 / m
        degrees, and order 0 is an axisymmetric a(r).
    sampling : str, optional
        Where the values of its node-wise parameters are given: 'rings',
        at the radii of the rings, or 'subrings', at the rings it is
        evaluated on (see the package docstring).
    name : str, optional
        Its name, which prefixes its parameters (see Trait).

    Raises
    ------
    ValueError
        If an option is not valid.
    """

    config_start = dict(order=2)

    @staticmethod
    def type() -> str:
        return 'nw_harmonic'

    @staticmethod
    def type_title() -> str:
        return 'Harmonic (per ring)'

    @staticmethod
    def uid() -> int:
        return PT_UID_NW_HARMONIC

    def __init__(
            self,
            direction: VPTDirectionChoice,
            order: Annotated[int, Ge(0)],
            sampling: SamplingChoice = SAMPLING_DEFAULT,
            name: str | None = None
    ):
        check_options(VPTraitNWHarmonic.__init__, locals())
        super().__init__(
            Direction(direction), Harmonic(order), Sampling(sampling),
            name=name)

    def params_rnw(self, nnodes: int) -> dict[str, ParamDesc]:
        return self._option(Harmonic).params(nnodes, unit='km/s')

    def axisymmetric(self) -> bool:
        # A harmonic of order 0 is uniform
        return self._option(Harmonic).order == 0


class VPTraitWedge(_DirectedVPTrait):
    """
    A uniform speed within two opposite wedges of a disk, and 0 outside
    them (e.g. a radial flow). As DysmalPy's UniformWedgeFlow, it is v
    at the azimuths within s / 2 of p or of p + 180 degrees,
    |cos(theta - p)| >= cos(s / 2), and 0 at the others. Its parameters:
    v, p (degrees) and s (degrees, the full width of each wedge).

    Its wedges have sharp edges, which p and s place: the model, which
    samples the wedges at points, does not change while an edge moves
    between two of them, so that fits by the slopes of the chi-square
    (least squares) do not move p and s, and give them errors of 0. Fit
    them with a fitter that takes no slopes (e.g. CMA-ES, or a sampler).
    """

    @staticmethod
    def type() -> str:
        return 'wedge'

    @staticmethod
    def type_title() -> str:
        return 'Wedge flow'

    @staticmethod
    def uid() -> int:
        return VPT_UID_WEDGE

    def params_sm(self) -> dict[str, ParamDesc]:
        return {
            self.speed(): self._speed_pdesc('the speed within the wedges', 50),
            'p': ParamScalarDesc(
                title='Wedge azimuth',
                desc='the azimuth of the middle of a wedge', unit='deg',
                default=0, period=180),
            's': ParamScalarDesc(
                title='Wedge width', desc='the full width of each wedge',
                min=0, max=180, unit='deg', default=30)}

    def axisymmetric(self) -> bool:
        return False

    def azimuthal_edges(
            self,
            r: np.ndarray,
            params: dict[str, np.ndarray],
            subrnodes: Sequence[float]
    ) -> np.ndarray | None:
        p, s = params['p'], params['s']
        return np.tile(
            [p - s / 2, p + s / 2, p + 180 - s / 2, p + 180 + s / 2],
            (len(r), 1))


class VPTraitBar(VPTraitPlanar):
    """
    A uniform flow along a bar, in the plane of a disk, away from its
    centre on both sides (inwards if v < 0). As DysmalPy's
    UniformBarFlow, it is the speed v along the axis of the bar within
    the strip of the full width s along the axis, and 0 outside. The
    axis is at the azimuth p (and p + 180 degrees); at the distance x
    along it (positive towards p) and y across it, the velocity is v
    sign(x) along the axis where |y| < s / 2, with v_y = v sign(x)
    sin(p). The strip reaches the edge of the disk. Its parameters: v, p
    (degrees) and s (arcsec).

    Its strip has sharp edges, which s places: the model, which samples
    the strip at points, does not change while an edge moves between two
    of them, so that fits by the slopes of the chi-square (least
    squares) do not move s, and give it an error of 0. Fit it with a
    fitter that takes no slopes (e.g. CMA-ES, or a sampler).

    Parameters
    ----------
    name : str, optional
        Its name, which prefixes its parameters (see Trait).
    """

    @staticmethod
    def type() -> str:
        return 'bar'

    @staticmethod
    def type_title() -> str:
        return 'Bar flow'

    @staticmethod
    def uid() -> int:
        return VPT_UID_BAR

    def params_sm(self) -> dict[str, ParamDesc]:
        return dict(
            v=ParamScalarDesc(
                title='Flow speed',
                desc='the speed along the axis, away from the centre',
                unit='km/s', default=50),
            p=ParamScalarDesc(
                title='Bar azimuth', desc='the azimuth of the axis of the bar',
                unit='deg', default=0, period=180),
            s=ParamScalarDesc(
                title='Bar width',
                desc='the full width of the strip of the flow', min=0,
                unit='arcsec', default=1))

    def azimuthal_edges(
            self,
            r: np.ndarray,
            params: dict[str, np.ndarray],
            subrnodes: Sequence[float]
    ) -> np.ndarray | None:
        return _splits_bar(r, params)


class VPTraitNWBar(VPTraitPlanar):
    """
    A flow along a bar whose speed is given at distances along it from
    its centre. As DysmalPy's VariableXBarFlow, it is as VPTraitBar,
    with the speed v(|x|) at the distance |x| from the centre along the
    axis, of a value at each node (at the distances of the radii of the
    nodes), and beyond the last node, that of the last (a bar that ends:
    speeds of 0 from its length on). Its parameters: p (degrees) and s
    (arcsec); v, node-wise. Fit s with a fitter that takes no slopes
    (see VPTraitBar).

    Parameters
    ----------
    sampling : str, optional
        Where the values of its node-wise parameters are given: 'rings',
        at the radii of the rings, or 'subrings', at the rings it is
        evaluated on (see the package docstring).
    name : str, optional
        Its name, which prefixes its parameters (see Trait).

    Raises
    ------
    ValueError
        If an option is not valid.
    """

    @staticmethod
    def type() -> str:
        return 'nw_bar'

    @staticmethod
    def type_title() -> str:
        return 'Bar flow (per ring)'

    @staticmethod
    def uid() -> int:
        return VPT_UID_NW_BAR

    def __init__(
            self,
            sampling: SamplingChoice = SAMPLING_DEFAULT,
            name: str | None = None
    ):
        check_options(VPTraitNWBar.__init__, locals())
        super().__init__(Sampling(sampling), name=name)

    def params_sm(self) -> dict[str, ParamDesc]:
        return dict(
            p=ParamScalarDesc(
                title='Bar azimuth', desc='the azimuth of the axis of the bar',
                unit='deg', default=0, period=180),
            s=ParamScalarDesc(
                title='Bar width',
                desc='the full width of the strip of the flow', min=0,
                unit='arcsec', default=1))

    def params_rnw(self, nnodes: int) -> dict[str, ParamDesc]:
        return dict(v=ParamVectorDesc(
            nnodes, title='Flow speed',
            desc='the speed along the axis, away from the centre, at '
                 'the distance of each ring', unit='km/s', default=50))

    def azimuthal_edges(
            self,
            r: np.ndarray,
            params: dict[str, np.ndarray],
            subrnodes: Sequence[float]
    ) -> np.ndarray | None:
        return _splits_bar(r, params)


class VPTraitMass(VPTrait):
    """
    The rotation curve of the mass of its galaxy, which the galaxy
    computes at each evaluation, with or without pressure support. It is
    the circular velocity (see gbkfit.model.mass) at the rings it is
    evaluated on, and beyond its last ring, at the radii of its tail
    (see SAMPLING_TAIL; linear between them, and beyond the last, its
    value there), from the parameters of the distance and the mass of
    its galaxy, and with pressure support, the rotation of the gas of
    its disk in that gravity; 0 where its square is negative (the mass
    pulls outwards, e.g. inside a ring, or the pressure exceeds the
    gravity: no rotation, as DysmalPy takes it), NaN where it is
    infinite (there is no circular orbit, e.g. at a jump of the surface
    density of a thin disk). A tangential speed (it has no option
    direction). It has no parameters of its own, and its galaxy must
    have mass.

    The rotation is the same at every height, or with the velocity
    height trait 'mass', that of the gravity at each height
    (see VHTraitMass).

    Parameters
    ----------
    name : str, optional
        Its name, which prefixes its parameters (see Trait).
    """

    @staticmethod
    def type() -> str:
        return 'mass'

    @staticmethod
    def type_title() -> str:
        return 'Rotation from the mass'

    @staticmethod
    def uid() -> int:
        return VPT_UID_TABLE

    def __init__(self, name: str | None = None):
        check_options(VPTraitMass.__init__, locals())
        super().__init__(name=name)

    def direction(self) -> str:
        return 'tan'

    def sampling(self) -> str:
        return SAMPLING_TAIL

    def params_rnw(self, nnodes: int) -> dict[str, ParamDesc]:
        return dict(vt=ParamVectorDesc(
            nnodes, title='Rotation speed',
            desc='the rotation in the gravity of the galaxy', unit='km/s',
            default=200))

    def from_galaxy(self) -> RotationInput:
        return RotationInput(('vt',))
