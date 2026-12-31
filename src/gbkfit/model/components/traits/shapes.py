"""
The shapes that traits of several families share, each declared once: a
mixin of its type, title and uid in the native kernels (the same in
every family), whether it is axisymmetric, and its parameters. Its
amplitude a is what its family says (see Amplitude): a surface density
(rpt), a velocity dispersion (dpt), ...; the concrete classes of the
families (e.g. RPTraitGauss and DPTraitGauss) keep their own names,
docstrings and options, and the maths that only their family has
(e.g. the cloud flux of a density).

The module also holds the factors of the height traits (e.g.
OneFactor), which the velocity and the dispersion height traits share.

References
----------
Moffat A. F. J., 1969, A&A 3, 455
"""

import abc
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from gbkfit.config import check_options
from gbkfit.math.curves import Curve
from gbkfit.params import ParamDesc
from gbkfit.params.pdescs import ParamScalarDesc, ParamVectorDesc
from ..curves import (
    broken_exponential, broken_exponential_pdescs, core_sersic,
    core_sersic_pdescs, ferrers, ferrers_pdescs)
from ..peaks import PEAK_CHANGE
from .base import (
    Amplitude, Cores, params_nw_distortion, splits_nw_distortion)
from .options import (
    SAMPLING_DEFAULT, Blobs, Harmonic, Nodewise, Sampling, SamplingChoice)


__all__ = [
    'HT_UID_EXP',
    'HT_UID_GAUSS',
    'HT_UID_LINEAR',
    'HT_UID_ONE',
    'PT_UID_BROKEN_EXP',
    'PT_UID_CORE_SERSIC',
    'PT_UID_EXP',
    'PT_UID_FERRERS',
    'PT_UID_GAUSS',
    'PT_UID_GAUSS_RING',
    'PT_UID_GGAUSS',
    'PT_UID_LORENTZ',
    'PT_UID_MIXTURE_EXP',
    'PT_UID_MIXTURE_GAUSS',
    'PT_UID_MIXTURE_GGAUSS',
    'PT_UID_MIXTURE_MOFFAT',
    'PT_UID_MOFFAT',
    'PT_UID_NW_DISTORTION',
    'PT_UID_NW_HARMONIC',
    'PT_UID_NW_UNIFORM',
    'PT_UID_SECH2',
    'PT_UID_UNIFORM',
    'BrokenExponentialShape',
    'CoreSersicShape',
    'ExponentialFactor',
    'ExponentialShape',
    'FerrersShape',
    'GGaussShape',
    'GaussFactor',
    'GaussRingShape',
    'GaussShape',
    'LinearFactor',
    'LorentzShape',
    'MixtureExponentialShape',
    'MixtureGGaussShape',
    'MixtureGaussShape',
    'MixtureMoffatShape',
    'MoffatShape',
    'NWDistortionShape',
    'NWHarmonicShape',
    'NWUniformShape',
    'OneFactor',
    'Sech2Shape',
    'UniformShape'
]


# The uids of the shapes in the native kernels (PT_UID_* in
# core/traits/uids.hpp): the same in every family; the traits of one
# family alone have uids from 201 (see each family), so that the kernels
# take the shapes in the default case of the switch of each family
PT_UID_UNIFORM = 1
PT_UID_EXP = 2
PT_UID_GAUSS = 3
PT_UID_GGAUSS = 4
PT_UID_LORENTZ = 5
PT_UID_MOFFAT = 6
PT_UID_SECH2 = 7
PT_UID_BROKEN_EXP = 8
PT_UID_CORE_SERSIC = 9
PT_UID_GAUSS_RING = 10
PT_UID_FERRERS = 11
PT_UID_MIXTURE_EXP = 51
PT_UID_MIXTURE_GAUSS = 52
PT_UID_MIXTURE_GGAUSS = 53
PT_UID_MIXTURE_MOFFAT = 54
PT_UID_NW_UNIFORM = 101
PT_UID_NW_HARMONIC = 102
PT_UID_NW_DISTORTION = 103


def _gauss_core(s: np.ndarray) -> np.ndarray:
    """Return the width of the core of exp(-(r / s)^2 / 2)."""
    return s * np.sqrt(2 * PEAK_CHANGE)


def _ggauss_core(s: np.ndarray, b: npt.ArrayLike) -> np.ndarray:
    """Return the width of the core of exp(-(r / s)^b)."""
    return s * PEAK_CHANGE ** (1 / np.asarray(b))


def _moffat_core(s: np.ndarray, b: npt.ArrayLike) -> np.ndarray:
    """Return the width of the core of (1 + (r / s)^2)^-b."""
    with np.errstate(divide='ignore', over='ignore'):
        return s * np.sqrt(np.expm1(PEAK_CHANGE / np.asarray(b)))


class _Shape(abc.ABC):
    """
    A shape that traits of several families share: its amplitude is that
    of the family of the trait (its class attribute AMPLITUDE).
    """
    AMPLITUDE: Amplitude

    def axisymmetric(self) -> bool:
        return True


class _CentralShape(_Shape):
    """A shape that peaks at the centre."""

    def cores(self, params: dict[str, np.ndarray]) -> Cores:
        return Cores(
            np.zeros(1), np.zeros(1), np.atleast_1d(self._core(params)))

    @abc.abstractmethod
    def _core(self, params: dict[str, np.ndarray]) -> np.ndarray:
        """Return the width of its core (see PTrait.cores)."""


class UniformShape(_Shape):
    """The uniform shape: a."""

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
        return dict(a=self.AMPLITUDE.level())


class ExponentialShape(_CentralShape):
    """The exponential shape: a exp(-r / s)."""

    @staticmethod
    def type() -> str:
        return 'exponential'

    @staticmethod
    def type_title() -> str:
        return 'Exponential'

    @staticmethod
    def uid() -> int:
        return PT_UID_EXP

    def params_sm(self) -> dict[str, ParamDesc]:
        return dict(a=self.AMPLITUDE.central(), s=ParamScalarDesc(
            title='Scale length',
            desc=f"the radius where the {self.AMPLITUDE.quantity} falls by "
                 f"a factor e",
            min=0, min_exclusive=True, unit='arcsec', default=1))

    def _core(self, params: dict[str, np.ndarray]) -> np.ndarray:
        return _ggauss_core(params['s'], 1)


class GaussShape(_CentralShape):
    """The Gaussian shape: a exp(-r^2 / (2 s^2))."""

    @staticmethod
    def type() -> str:
        return 'gauss'

    @staticmethod
    def type_title() -> str:
        return 'Gaussian'

    @staticmethod
    def uid() -> int:
        return PT_UID_GAUSS

    def params_sm(self) -> dict[str, ParamDesc]:
        return dict(a=self.AMPLITUDE.central(), s=ParamScalarDesc(
            title='Width (sigma)',
            desc="the standard deviation of the Gaussian",
            min=0, min_exclusive=True, unit='arcsec', default=1))

    def _core(self, params: dict[str, np.ndarray]) -> np.ndarray:
        return _gauss_core(params['s'])


class GGaussShape(_CentralShape):
    """The generalised Gaussian shape: a exp(-(r / s)^b)."""

    @staticmethod
    def type() -> str:
        return 'ggauss'

    @staticmethod
    def type_title() -> str:
        return 'Generalised Gaussian'

    @staticmethod
    def uid() -> int:
        return PT_UID_GGAUSS

    def params_sm(self) -> dict[str, ParamDesc]:
        return dict(
            a=self.AMPLITUDE.central(),
            s=ParamScalarDesc(
                title='Scale length',
                desc=f"the radius where the {self.AMPLITUDE.quantity} falls "
                     f"by a factor e",
                min=0, min_exclusive=True, unit='arcsec', default=1),
            b=ParamScalarDesc(
                title='Shape',
                desc="the shape: 1 is the exponential, 2 a Gaussian",
                min=0, min_exclusive=True, unit='', default=1))

    def _core(self, params: dict[str, np.ndarray]) -> np.ndarray:
        return _ggauss_core(params['s'], params['b'])


class LorentzShape(_CentralShape):
    """The Lorentzian shape: a / (1 + (r / s)^2)."""

    @staticmethod
    def type() -> str:
        return 'lorentz'

    @staticmethod
    def type_title() -> str:
        return 'Lorentzian'

    @staticmethod
    def uid() -> int:
        return PT_UID_LORENTZ

    def params_sm(self) -> dict[str, ParamDesc]:
        return dict(a=self.AMPLITUDE.central(), s=ParamScalarDesc(
            title='Half width at half maximum',
            desc=f"the radius where the {self.AMPLITUDE.quantity} falls to "
                 f"half", min=0, min_exclusive=True, unit='arcsec', default=1))

    def _core(self, params: dict[str, np.ndarray]) -> np.ndarray:
        return _moffat_core(params['s'], 1)


class MoffatShape(_CentralShape):
    """The Moffat shape: a (1 + (r / s)^2)^-b."""

    @staticmethod
    def type() -> str:
        return 'moffat'

    @staticmethod
    def type_title() -> str:
        return 'Moffat'

    @staticmethod
    def uid() -> int:
        return PT_UID_MOFFAT

    def params_sm(self) -> dict[str, ParamDesc]:
        return dict(
            a=self.AMPLITUDE.central(),
            s=ParamScalarDesc(
                title='Core radius', desc="the radius of the flat core",
                min=0, min_exclusive=True, unit='arcsec', default=1),
            b=ParamScalarDesc(
                title='Power index',
                desc="the power of the fall, as r^(-2b) far out",
                min=0, unit='', default=2))

    def _core(self, params: dict[str, np.ndarray]) -> np.ndarray:
        return _moffat_core(params['s'], params['b'])


class Sech2Shape(_CentralShape):
    """The sech^2 shape: a sech^2(r / s)."""

    @staticmethod
    def type() -> str:
        return 'sech2'

    @staticmethod
    def type_title() -> str:
        return 'Sech-squared'

    @staticmethod
    def uid() -> int:
        return PT_UID_SECH2

    def params_sm(self) -> dict[str, ParamDesc]:
        return dict(a=self.AMPLITUDE.central(), s=ParamScalarDesc(
            title='Scale length', desc="the scale length of the sech^2",
            min=0, min_exclusive=True, unit='arcsec', default=1))

    def _core(self, params: dict[str, np.ndarray]) -> np.ndarray:
        return params['s'] * np.arccosh(np.exp(PEAK_CHANGE / 2))


class CurveShape(_CentralShape):
    """
    A shape of several scales, its amplitude times a curve of the radius
    (see math.curves.Curve), which the kernels take too.
    """

    @abc.abstractmethod
    def curve(self, params: dict[str, np.ndarray]) -> Curve:
        """Return its curve at the values of its parameters."""

    def _core(self, params: dict[str, np.ndarray]) -> np.ndarray:
        return self.curve(params).core(PEAK_CHANGE)


class BrokenExponentialShape(CurveShape):
    """
    An exponential with a break: a at the centre, of the scale length s1
    out to the radius rb and s2 beyond it, changing over the width w
    (see math.curves.BrokenExponential).
    """

    @staticmethod
    def type() -> str:
        return 'broken_exponential'

    @staticmethod
    def type_title() -> str:
        return 'Broken exponential'

    @staticmethod
    def uid() -> int:
        return PT_UID_BROKEN_EXP

    def params_sm(self) -> dict[str, ParamDesc]:
        return dict(a=self.AMPLITUDE.central()) | broken_exponential_pdescs()

    def curve(self, params: dict[str, np.ndarray]) -> Curve:
        return broken_exponential(params)


class CoreSersicShape(CurveShape):
    """
    A Sersic profile of re and n with a core: a at the break radius rb,
    and within it r^-g, changing as sharply as b
    (see math.curves.CoreSersic).
    """

    @staticmethod
    def type() -> str:
        return 'core_sersic'

    @staticmethod
    def type_title() -> str:
        return 'Core-Sersic'

    @staticmethod
    def uid() -> int:
        return PT_UID_CORE_SERSIC

    def params_sm(self) -> dict[str, ParamDesc]:
        return dict(a=self.AMPLITUDE.at_break()) | core_sersic_pdescs()

    def curve(self, params: dict[str, np.ndarray]) -> Curve:
        return core_sersic(params)


class FerrersShape(CurveShape):
    """
    A Ferrers profile: a at the centre, flat there, which ends at the
    radius rout: a (1 - (r / rout)^2)^b (see math.curves.Ferrers).
    """

    @staticmethod
    def type() -> str:
        return 'ferrers'

    @staticmethod
    def type_title() -> str:
        return 'Ferrers'

    @staticmethod
    def uid() -> int:
        return PT_UID_FERRERS

    def params_sm(self) -> dict[str, ParamDesc]:
        return dict(a=self.AMPLITUDE.central()) | ferrers_pdescs()

    def curve(self, params: dict[str, np.ndarray]) -> Curve:
        return ferrers(params)


class GaussRingShape(_Shape):
    """
    The Gaussian ring: a exp(-(r - r0)^2 / (2 s^2)), of the radius r0
    (the parameter r).
    """

    @staticmethod
    def type() -> str:
        return 'gauss_ring'

    @staticmethod
    def type_title() -> str:
        return 'Gaussian ring'

    @staticmethod
    def uid() -> int:
        return PT_UID_GAUSS_RING

    def params_sm(self) -> dict[str, ParamDesc]:
        return dict(
            a=self.AMPLITUDE.level(),
            r=ParamScalarDesc(
                title='Radius', desc="the radius of the ring", min=0,
                unit='arcsec', default=5),
            s=ParamScalarDesc(
                title='Width (sigma)',
                desc="the standard deviation of the ring across it",
                min=0, min_exclusive=True, unit='arcsec', default=1))


class _Blobs(_Shape):
    """
    A shape of elliptical blobs (see options.Blobs): the columns of
    their table, of the amplitudes of its family, and with the shape b
    of the 7-parameter mixtures, of the valid range _SHAPE (None without
    b).
    """

    config_titles = dict(nblobs='Blobs')
    config_start = dict(nblobs=1)

    _SHAPE: dict | None = None

    def axisymmetric(self) -> bool:
        return False

    def params_sm(self) -> dict[str, ParamDesc]:
        return self._option(Blobs).params(
            shape=self._SHAPE, unit=self.AMPLITUDE.unit)

    def cores(self, params: dict[str, np.ndarray]) -> Cores:
        # Those of its blobs with light, along their minor axes
        lit = params['a'] != 0
        r, t, s, q = (params[name][lit] for name in ('r', 't', 's', 'q'))
        shape = params['b'][lit] if 'b' in params else None
        return Cores(r, t, self._core(s, shape) * np.minimum(q, 1))

    @abc.abstractmethod
    def _core(self, s: np.ndarray, b: np.ndarray | None) -> np.ndarray:
        """
        Return the width of the core of each blob (see PTrait.cores)
        along its major axis, of the scale s and the shape b.
        """


class MixtureExponentialShape(_Blobs):
    """Blobs, each an exponential of the elliptical distance."""

    @staticmethod
    def type() -> str:
        return 'mixture_exponential'

    @staticmethod
    def type_title() -> str:
        return 'Exponential blobs'

    @staticmethod
    def uid() -> int:
        return PT_UID_MIXTURE_EXP

    def _core(self, s: np.ndarray, b: np.ndarray | None) -> np.ndarray:
        return _ggauss_core(s, 1)


class MixtureGaussShape(_Blobs):
    """Blobs, each a Gaussian of the elliptical distance."""

    @staticmethod
    def type() -> str:
        return 'mixture_gauss'

    @staticmethod
    def type_title() -> str:
        return 'Gaussian blobs'

    @staticmethod
    def uid() -> int:
        return PT_UID_MIXTURE_GAUSS

    def _core(self, s: np.ndarray, b: np.ndarray | None) -> np.ndarray:
        return _gauss_core(s)


class MixtureGGaussShape(_Blobs):
    """Blobs, each a generalised Gaussian of the elliptical distance."""
    _SHAPE = dict(min=0, min_exclusive=True)

    @staticmethod
    def type() -> str:
        return 'mixture_ggauss'

    @staticmethod
    def type_title() -> str:
        return 'Generalised Gaussian blobs'

    @staticmethod
    def uid() -> int:
        return PT_UID_MIXTURE_GGAUSS

    def _core(self, s: np.ndarray, b: np.ndarray | None) -> np.ndarray:
        return _ggauss_core(s, b)


class MixtureMoffatShape(_Blobs):
    """Blobs, each a Moffat profile of the elliptical distance."""
    _SHAPE = dict(min=0)

    @staticmethod
    def type() -> str:
        return 'mixture_moffat'

    @staticmethod
    def type_title() -> str:
        return 'Moffat blobs'

    @staticmethod
    def uid() -> int:
        return PT_UID_MIXTURE_MOFFAT

    def _core(self, s: np.ndarray, b: np.ndarray | None) -> np.ndarray:
        return _moffat_core(s, b)


class NWUniformShape(_Shape):
    """The value at each ring: a(r)."""

    @staticmethod
    def type() -> str:
        return 'nw_uniform'

    @staticmethod
    def type_title() -> str:
        return 'Uniform (per ring)'

    @staticmethod
    def uid() -> int:
        return PT_UID_NW_UNIFORM

    def params_rnw(self, nnodes: int) -> dict[str, ParamDesc]:
        return dict(a=self.AMPLITUDE.rings(nnodes))


class NWHarmonicShape(_Shape):
    """A harmonic at each ring: a(r) cos(m (theta - p(r)))."""

    @staticmethod
    def type() -> str:
        return 'nw_harmonic'

    @staticmethod
    def type_title() -> str:
        return 'Harmonic (per ring)'

    @staticmethod
    def uid() -> int:
        return PT_UID_NW_HARMONIC

    def axisymmetric(self) -> bool:
        # A harmonic of order 0 is uniform
        return self._option(Harmonic).order == 0

    def params_rnw(self, nnodes: int) -> dict[str, ParamDesc]:
        return self._option(Harmonic).params(nnodes, unit=self.AMPLITUDE.unit)


class NWDistortionShape(_Shape):
    """
    A value around one azimuth at each ring:
    a(r) exp(-(dtheta r)^2 / (2 s(r)^2)).
    """

    @staticmethod
    def type() -> str:
        return 'nw_distortion'

    @staticmethod
    def type_title() -> str:
        return 'Distortion (per ring)'

    @staticmethod
    def uid() -> int:
        return PT_UID_NW_DISTORTION

    def axisymmetric(self) -> bool:
        return False

    def params_rnw(self, nnodes: int) -> dict[str, ParamDesc]:
        return params_nw_distortion(nnodes, unit=self.AMPLITUDE.unit)

    def azimuthal_edges(
            self,
            r: np.ndarray,
            params: dict[str, np.ndarray],
            subrnodes: Sequence[float]
    ) -> np.ndarray | None:
        return splits_nw_distortion(r, params, subrnodes)


# The uids of the factors of the height in the native kernels
# (HT_UID_* in core/traits/uids.hpp): the same for the velocity (vht)
# and the dispersion (dht); vht_mass, of the velocity alone, has its own
HT_UID_ONE = 1
HT_UID_LINEAR = 2
HT_UID_EXP = 3
HT_UID_GAUSS = 4

# The parameters of the factors of one parameter, by name: the title,
# the description and the lower bound (exclusive; None: no bound)
_FACTOR_PARAMS = dict(
    z0=('Onset height', "the height above which the factor grows", None),
    s=('Scale height', "the height over which the factor falls", 0.0))


class OneFactor:
    """The factor 1 of the height: no change with it."""

    @staticmethod
    def type() -> str:
        return 'one'

    @staticmethod
    def type_title() -> str:
        return 'Constant'

    @staticmethod
    def uid() -> int:
        return HT_UID_ONE


class _FactorP1:
    """
    A factor of the height of one parameter (param_name), node-wise if
    nodewise: of a velocity or a dispersion height trait (vht, dht).
    """

    def __init__(
            self,
            nodewise: bool = False,
            sampling: SamplingChoice = SAMPLING_DEFAULT,
            name: str | None = None
    ):
        check_options(_FactorP1.__init__, locals())
        super().__init__(Nodewise(nodewise), Sampling(sampling), name=name)

    @staticmethod
    def param_name() -> str:
        """Return the name of its parameter."""
        raise NotImplementedError

    def params_sm(self) -> dict[str, ParamDesc]:
        name = self.param_name()
        title, desc, low = _FACTOR_PARAMS[name]
        return {} if self.nodewise() else {name: ParamScalarDesc(
            title=title, desc=desc, min=low, min_exclusive=low is not None,
            unit='arcsec', default=1)}

    def params_rnw(self, nnodes: int) -> dict[str, ParamDesc]:
        name = self.param_name()
        title, desc, low = _FACTOR_PARAMS[name]
        return {} if not self.nodewise() else {name: ParamVectorDesc(
            nnodes, title=title, desc=desc, min=low,
            min_exclusive=low is not None, unit='arcsec', default=1)}


class LinearFactor(_FactorP1):
    """The factor max(0, |z| - z0), which grows above the height z0."""

    @staticmethod
    def type() -> str:
        return 'linear'

    @staticmethod
    def type_title() -> str:
        return 'Linear'

    @staticmethod
    def uid() -> int:
        return HT_UID_LINEAR

    @staticmethod
    def param_name() -> str:
        return 'z0'


class ExponentialFactor(_FactorP1):
    """The factor exp(-|z| / s), which falls with the scale height s."""

    @staticmethod
    def type() -> str:
        return 'exponential'

    @staticmethod
    def type_title() -> str:
        return 'Exponential'

    @staticmethod
    def uid() -> int:
        return HT_UID_EXP

    @staticmethod
    def param_name() -> str:
        return 's'


class GaussFactor(_FactorP1):
    """
    The factor exp(-z^2 / (2 s^2)), which falls with the scale height s.
    """

    @staticmethod
    def type() -> str:
        return 'gauss'

    @staticmethod
    def type_title() -> str:
        return 'Gaussian'

    @staticmethod
    def uid() -> int:
        return HT_UID_GAUSS

    @staticmethod
    def param_name() -> str:
        return 's'
