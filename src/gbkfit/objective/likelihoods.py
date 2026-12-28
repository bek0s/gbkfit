"""
The likelihoods: how the model of an observation is compared with its
data, the noise model of the data (see Likelihood): Gaussian (with
fitted noise, upper limits and correlated noise), or a Python function
of the user; and the likelihoods of the observations of a group
(see Likelihoods).
"""

import abc
import copy
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from numbers import Real
from typing import (
    TYPE_CHECKING, Annotated, Any, Literal, NamedTuple, Self, TypeAlias)

import astropy.units
import numpy as np
from annotated_types import Ge, Lt
from pydantic import FiniteFloat

from gbkfit.config import (
    Choices, FilePath, FinitePositive, InputError, TypedParser,
    TypedSerializable, check_names, check_options, config_path, error_location)
from gbkfit.dataset import Dataset
from gbkfit.params import (
    ParamDesc, ParamScalarDesc, ParamValues, pdescs_with_units)
from gbkfit.utils import funcutils, iterutils

if TYPE_CHECKING:
    from gbkfit.observation import Observation, ObservationGroup


__all__ = [
    'MAX_CORRELATED_PIXELS',
    'FittedNoise',
    'Likelihood',
    'LikelihoodGauss',
    'LikelihoodUser',
    'Likelihoods',
    'UpperLimit',
    'channel_mask',
    'correlated_pixels',
    'likelihood_parser'
]


# The weight of the data of an item in the chi-square, at least 0
_Weight: TypeAlias = Annotated[float, Ge(0)]

# What the function of a LikelihoodUser returns
_Form: TypeAlias = Annotated[
    Literal['residuals', 'log_likelihood'],
    Choices(residuals='Residuals', log_likelihood='Log-likelihood')]


# The most pixels of the sky over which the noise of a data item can be
# correlated (see LikelihoodGauss): working out its whitening holds four
# dense n x n matrices of float64 at once, 32 n^2 bytes (12.8 GB)
MAX_CORRELATED_PIXELS = 20000


class FittedNoise(NamedTuple):
    """
    How the noise of a data item is fitted (see LikelihoodGauss); in a
    configuration, a dict of its fields.

    Parameters
    ----------
    scale : bool, optional
        Whether its errors are times a fitted scale.
    scale_min : float, optional
        The smallest scale (e.g. 0.01); required with the scale, and
        only with it.
    jitter : bool, optional
        Whether a fitted jitter adds to its errors in quadrature.
    """

    config_titles = dict(
        scale='Fitted scale', scale_min='Smallest scale',
        jitter='Fitted jitter')

    scale: bool = False
    scale_min: FinitePositive | None = None
    jitter: bool = False


class UpperLimit(NamedTuple):
    """
    The upper limit of the masked values of a data item
    (see LikelihoodGauss); in a configuration, a dict of its fields.

    Parameters
    ----------
    limit : float
        The limit, in the units of the data.
    error : float
        The noise of the non-detections, in the units of the data.
    """

    config_titles = dict(limit='Limit', error='Noise')

    limit: FiniteFloat
    error: FinitePositive


class Likelihood(TypedSerializable, abc.ABC):
    """
    How the model of an observation is compared with its data: the noise
    model of the data. It can have parameters of its own, whose names
    start with its prefix (see with_prefix): that of its observation
    (see Likelihoods).
    """

    # The start of the names of its parameters
    _prefix: str = ''

    def with_prefix(self, prefix: str) -> Self:
        """
        Return a copy of it whose parameters have names that start with
        a prefix (e.g. 'muse_', for 'muse_noise_scale_moment1').
        """
        likelihood = copy.copy(self)
        likelihood._prefix = prefix
        return likelihood

    def pdescs(self) -> dict[str, ParamDesc]:
        """
        Return the parameters of the likelihood, by name; those whose
        units depend on the data have none (see param_units).
        """
        return {}

    def param_units(
            self, data: Dataset
    ) -> dict[str, astropy.units.UnitBase | None]:
        """
        Return the units of its parameters that depend on the data of
        its observation (e.g. the jitter of a fitted noise, in the unit
        of its data item), if known, by name; none here.
        """
        return {}

    def gives_residuals(self) -> bool:
        """
        Check whether it gives residuals (e.g. for least squares and
        covariances), or only its chi-square (see LikelihoodUser); here,
        it does.
        """
        return True

    def check(self, keys: Collection[str], data: Dataset | None) -> None:
        """
        Check that it suits an observation of the given data items, of
        the given data; without data, as far as their items tell
        (e.g. the likelihood of the fit that a setup of mock data
        prepares).

        Parameters
        ----------
        keys : Collection of str
            The names of the data items of the observation.
        data : Dataset or None
            The data, if any.

        Raises
        ------
        ValueError
            If it does not (e.g. its options name items that the
            observation does not have); here, it suits any.
        """

    def noise(
            self,
            key: str,
            error: np.ndarray | None,
            params: ParamValues
    ) -> np.ndarray:
        """
        Return the noise of the values of the data item of the given
        name, of its errors, at the values of the parameters
        (e.g. with a fitted noise; see LikelihoodGauss): the errors
        here, 1 where it has none.

        Parameters
        ----------
        key : str
            The name of the data item.
        error : np.ndarray or None
            Its errors, if any.
        params : ParamValues
            The values of the parameters, by name (see pdescs).

        Returns
        -------
        np.ndarray
            The noise, of the shape of the errors (a scalar without
            them).
        """
        return np.ones(()) if error is None else error

    def unit_noise_items(self, data: Dataset) -> list[str]:
        """
        Return the names of the items of the given data whose values
        count with a noise of 1 in their unit (see noise): here, those
        without errors. Their chi-square, and the uncertainties of a
        fit, are then of that noise, not of theirs. It reads no values
        of the data.
        """
        return [key for key, item in data.items() if not item.has_error()]

    @abc.abstractmethod
    def takes_missing_values(self) -> bool:
        """
        Check whether it takes the values missing from the model where
        the data have some (e.g. the velocity of a spectrum below the
        flux_floor of a moment map; see LikelihoodGauss).
        """

    def linear_form(
            self, keys: Collection[str], data: Dataset | None
    ) -> str | None:
        """
        Return why its weighted residuals of the given data items of an
        observation are not W (m - d), linear in the model m by a map W
        of their own, or None if they are: elements of the form Additive
        can then be solved from them (see solvable, and
        Comparison.weighted_pieces). Here, they are not known to be.

        Parameters
        ----------
        keys : Collection of str
            The names of the data items.
        data : Dataset or None
            The data, if any; without, as far as the items tell
            (see check).

        Returns
        -------
        str or None
            Why they are not, or None.
        """
        return (
            f"the likelihood of the observation, {self.type()}, is not "
            f"known to be linear in the model")

    def pointwise_form(
            self, keys: Collection[str], data: Dataset | None
    ) -> str | None:
        """
        Return why its weighted residual of each value of the given data
        items of an observation is not c (m - d), of the model m of that
        value alone (W of linear_form diagonal), or None if it is:
        elements of the forms Orbits and FluxScale can then be solved
        from them (see solvable, Comparison.pointwise_factors and
        Comparison.scale_sums). Here, the reason of linear_form.

        Parameters
        ----------
        keys, data
            See linear_form.

        Returns
        -------
        str or None
            Why it is not, or None.
        """
        return self.linear_form(keys, data)


class LikelihoodGauss(Likelihood):
    """
    Independent Gaussian noise with the errors of the data: the weighted
    chi-squared.

    Where the data have a value but the model none (e.g. the velocity of
    a spectrum whose flux is below the flux_floor of a moment map),
    there is no residual to compute: the residual is then
    missing_residual. Counting such values as 0 would let a fit lower
    its chi-square by leaving values missing from its model where it
    fits the data badly (e.g. by making the model too faint there); a
    fixed residual stops that.

    The value is a choice, with no right answer, so it has no default:
    an observation whose model can have missing values needs it
    (e.g. moment maps of order 1 and above;
    see ObservationSky.model_can_have_missing_values). It is in errors,
    or in the units of the data where the data have no errors (e.g. km/s
    for velocities). A larger value guards better against a model with
    missing values, but weighs more where the data are odd; a missed
    value costs as much as a miss of missing_residual errors (e.g. 3). A
    better guard is to fit moment 0 (the flux, which the model always
    has) with the higher moments: where the model is too faint, its flux
    then counts with its own residual.

    The values the data mask count nothing, unless their data item has
    an upper limit (upper_limits): then every masked value is a
    non-detection (e.g. pixels clipped below a threshold, or blanked as
    empty), below the limit L, with noise e (the error of a value there;
    the data keep no errors where they are masked), both in the units of
    the data, and the model m pays where it is above it: the chi-square
    of the value is -2 log Phi((L - m) / e), Phi the normal cdf, the
    log-likelihood of censored data (about 0 for a model well below the
    limit, about ((m - L) / e)^2 well above it). Without limits a model
    could put light where the data are blank for free (e.g. a disk too
    large). The limits are for values of light (brightness, spectra,
    moment 0), not for velocities, of which a blank says nothing. The
    masked values outside the footprint of their dataset, if it has one
    (where the instrument looked, e.g. the field of an IFU, whose
    corners are blank but were never observed; see DatasetGrid), count
    nothing.

    With fitted_noise, the noise of data items is fitted: the errors e
    of an item (1 where the data have none) are times a scale f, and a
    jitter j adds to them in quadrature, so that each value has the
    noise sigma = sqrt((f e)^2 + j^2) in place of its error. Each is a
    parameter of the observation, '{name}_noise_scale_{item}' and
    '{name}_noise_jitter_{item}' (the observation needs a name;
    see Likelihoods). The scale is for errors that are off by a factor
    (e.g. too small, from noise correlated within the beam), and without
    errors it is the noise itself, in the unit of the data; the jitter,
    in the unit of the data, is for scatter that the model cannot make
    (e.g. turbulence in a velocity map, or clumps). Both at once need
    errors that differ between values: with equal errors only
    (f e)^2 + j^2 counts.

    A fitted noise makes the normalisation of the Gaussian count: each
    value adds c^2 log sigma^2 to -2 log L, c the factor of its residual
    (the weight of the item, times those of the model and of the data
    mask), which the residuals lack. The objective adds it, less a part
    that the noise does not change, as one more residual for each such
    item, after those of the data: its noise residual, never negative.
    Least squares then fit the noise too, and exactly, as do the other
    fitters. Masked values with an upper limit take the fitted noise of
    their error, but add nothing (a probability has no normalisation).
    Values missing from the model cost missing_residual, which does not
    take the noise, and add a term that the noise does not change. The
    chi-square has the noise residuals; the reduced chi-square of a fit
    does not (see ObjectiveEvaluation.noise_chi2).

    The residuals of a data item whose noise is correlated (see Data:
    e.g. by the beam of a radio image) are whitened. The noise of its
    values has the covariance S C S, S the diagonal of their noise
    (their errors, or sigma: the jitter is correlated as the noise) over
    their weights, and C the correlation of the noise of the data: its
    chi-square is r^T C^-1 r, of its residuals r (as above), the sum of
    the squares of the whitened residuals L^-1 r, L the Cholesky factor
    of C (C = L L^T). They are those of the values that the data do not
    mask, the values missing from the model among them (with
    missing_residual). C has a white floor f, (1 - f) C + f I, a share f
    of the variance without correlation, which keeps it positive
    definite where the shape of the correlation alone makes it singular
    (e.g. a Gaussian beam on pixels much smaller than it); the noise of
    a cube correlated on the sky and along its spectral axis has a floor
    on each, C = C_xy' (x) C_z'. The determinant of C is the same at
    every parameter, and left out of the log-likelihood. The noise
    residual of a fitted noise counts the values as the independent
    values they are worth (see Whitening), not as their number: the
    exact Gaussian of C would fit too small a scale where the noise of
    the data has less variance than the floor gives C (e.g. beam noise
    alone).

    The mask of spectra of correlated noise (a cube, or the spectra of a
    slit or of regions, whose noise can be correlated along their
    spectral axis alone) must keep whole spectra (the same positions in
    every channel it keeps; a channel it masks everywhere, e.g. a blank
    plane, is left out, and C_z' is that of the channels kept), so that
    C is that product; and the noise can be correlated on the sky over
    at most MAX_CORRELATED_PIXELS pixels (C_xy' is a dense matrix).
    Correlated noise does not go with upper limits (the probability of
    correlated non-detections has no closed form), or with solved flux
    scales of the item (see ObservationSky; the best scale of each
    spectrum would depend on the others). Observations of correlated
    noise are in float64 by default (see ObservationSky). Solved flux
    scales do not go with upper limits of their items either: they are
    solved without the terms of the limits.

    Parameters
    ----------
    weights : float or Mapping, optional
        The weight of all the data items, or of each, by name (1 for the
        others).
    missing_residual : float, optional
        The residual of a value the model does not have (see above).
    upper_limits : Mapping of str to UpperLimit, optional
        The upper limit of the masked values of data items, by name
        (none for the others); see above.
    fitted_noise : Mapping of str to FittedNoise, optional
        The fitted noise of data items, by name (none for the others):
        of each, its scale, its jitter, or both; see above.
    white_floor : float, optional
        The share of the variance of correlated noise taken as white, in
        [0, 1) (see above); 0.01 by default.

    Raises
    ------
    ValueError
        If the noise of an item fits neither its scale nor its jitter,
        or has scale_min without the scale or the scale without it.

    References
    ----------
    Sawicki, M. 2012, PASP, 124, 1208 (the likelihood of upper limits)
    """

    config_titles = dict(
        weights='Weights',
        missing_residual='Residual of missing model values',
        upper_limits='Upper limits',
        fitted_noise='Fitted noise',
        white_floor='Share of uncorrelated noise')

    @staticmethod
    def type() -> str:
        return 'gauss'

    @staticmethod
    def type_title() -> str:
        return 'Gaussian'

    def dump(self) -> dict[str, Any]:
        limits = {} if not self._upper_limits else dict(upper_limits={
            key: _record_config(limit)
            for key, limit in self._upper_limits.items()})
        fitted = {} if not self._fitted_noise else dict(fitted_noise={
            key: _record_config(item)
            for key, item in self._fitted_noise.items()})
        return (
            dict(type=self.type(), weights=self._weights,
                 missing_residual=self._missing_residual)
            | limits | fitted | dict(white_floor=self._white_floor))

    def __init__(
            self,
            weights: _Weight | Mapping[str, _Weight] = 1.0,
            missing_residual: Annotated[FiniteFloat, Ge(0)] | None = None,
            upper_limits: Mapping[str, UpperLimit] | None = None,
            fitted_noise: Mapping[str, FittedNoise] | None = None,
            white_floor: Annotated[float, Ge(0), Lt(1)] = 0.01
    ):
        check_options(LikelihoodGauss.__init__, locals())
        self._weights = (
            weights if isinstance(weights, Real) else dict(weights))
        self._missing_residual = (
            None if missing_residual is None else float(missing_residual))
        self._upper_limits = dict(upper_limits or {})
        for key, item in (fitted_noise or {}).items():
            _check_noise(key, item)
        self._fitted_noise = dict(fitted_noise or {})
        self._white_floor = float(white_floor)

    def pdescs(self) -> dict[str, ParamDesc]:
        """
        Return its parameters, by name: the scale and the jitter of the
        fitted noise of data items (see the class and with_prefix).
        """
        pdescs = {}
        for key, noise in self._fitted_noise.items():
            scale, jitter = self.noise_params(key)
            if scale is not None:
                pdescs[scale] = ParamScalarDesc(
                    title=f'Noise scale ({key})',
                    desc=f"the scale of the errors of {key}",
                    min=noise.scale_min,
                    default=max(1.0, noise.scale_min))
            if jitter is not None:
                pdescs[jitter] = ParamScalarDesc(
                    title=f'Noise jitter ({key})',
                    desc=f"the jitter of {key}, which adds to its errors in "
                         "quadrature",
                    min=0, default=0)
        return pdescs

    def param_units(
            self, data: Dataset
    ) -> dict[str, astropy.units.UnitBase | None]:
        # The jitter is in the unit of its data item, and so is the
        # scale of an item without errors (the noise itself); that of
        # errors has none
        units = {}
        for key in self._fitted_noise:
            scale, jitter = self.noise_params(key)
            item = data[key]
            if scale is not None:
                units[scale] = (
                    item.unit() if item.error() is None
                    else astropy.units.dimensionless_unscaled)
            if jitter is not None:
                units[jitter] = item.unit()
        return units

    def check(self, keys: Collection[str], data: Dataset | None) -> None:
        """
        Check that it suits an observation of the given data items, of
        the given data; without data, only that its options name its
        items.

        Parameters
        ----------
        keys : Collection of str
            The names of the data items of the observation.
        data : Dataset or None
            The data, if any.

        Raises
        ------
        ValueError
            If its options name items that the observation does not have
            (e.g. a typo in the names of the weights, the upper limits
            or the fitted noise), it fits both the scale and the jitter
            of the noise of an item whose errors are all equal, or the
            noise of an item is correlated and its mask does not keep
            the pixels of correlated noise (see correlated_pixels), or
            it has an upper limit.
        """
        weights = () if isinstance(self._weights, Real) else self._weights
        named = {*weights, *self._upper_limits, *self._fitted_noise}
        if unknown := sorted(named - set(keys)):
            raise ValueError(
                f"the options of the likelihood name data items that the "
                f"observation does not have: {unknown}; its items are "
                f"{list(keys)}")
        if data is None:
            return
        for key, noise in self._fitted_noise.items():
            if noise.scale and noise.jitter:
                _check_errors_differ(key, data)
        for key in keys:
            if (correlation := data.noise_correlation(key)) is None:
                continue
            correlated_pixels(
                key, channel_mask(data, key), correlation.spatial is not None)
            if self.upper_limit(key) is not None:
                raise ValueError(
                    f"the noise of '{key}' is correlated, which does not go "
                    f"with upper limits")

    def noise_params(self, key: str) -> tuple[str | None, str | None]:
        """
        Return the names of the parameters of the scale and of the
        jitter of the noise of the data item of the given name, None for
        those that are not fitted.
        """
        noise = self._fitted_noise.get(key)
        if noise is None:
            return None, None
        return (
            f'{self._prefix}noise_scale_{key}' if noise.scale else None,
            f'{self._prefix}noise_jitter_{key}' if noise.jitter else None)

    def noise(
            self,
            key: str,
            error: np.ndarray | None,
            params: ParamValues
    ) -> np.ndarray:
        """
        Return the noise of the values of the data item of the given
        name, of its errors (1 where it has none), at the values of the
        parameters: the errors, or with a fitted noise,
        sqrt((f e)^2 + j^2).
        """
        error = np.ones(()) if error is None else error
        scale, jitter = self.noise_values(key, params)
        return np.hypot(scale * error, jitter)

    def unit_noise_items(self, data: Dataset) -> list[str]:
        # Not those whose noise is scaled: the scale is the noise itself
        # (a jitter alone adds to the 1)
        return [
            key for key in super().unit_noise_items(data)
            if self.noise_params(key)[0] is None]

    def noise_values(
            self, key: str, params: ParamValues
    ) -> tuple[float, float]:
        """
        Return the scale and the jitter of the noise of the data item of
        the given name at the values of the parameters: 1 and 0 for
        those that are not fitted.
        """
        scale, jitter = self.noise_params(key)
        return (
            1.0 if scale is None else float(params[scale]),
            0.0 if jitter is None else float(params[jitter]))

    def weight(self, key: str) -> float:
        """Return the weight of the data item of the given name."""
        if isinstance(self._weights, Real):
            return self._weights
        return self._weights.get(key, 1.0)

    def missing_residual(self) -> float | None:
        """
        Return the residual of a value that the model does not have
        where the data have one, if given.
        """
        return self._missing_residual

    def takes_missing_values(self) -> bool:
        return self._missing_residual is not None

    def linear_form(
            self, keys: Collection[str], data: Dataset | None
    ) -> str | None:
        # Not of a data item with an upper limit, whose residuals of
        # the values below it are not linear; the residual of a value
        # missing from the model is a constant: models linear in the
        # light have every value, see ObservationSky.linear_in_light
        for key in keys:
            if key in self._upper_limits:
                return (
                    f"'{key}' has an upper limit, whose residuals are not "
                    f"linear in the model")
        return None

    def pointwise_form(
            self, keys: Collection[str], data: Dataset | None
    ) -> str | None:
        # Nor of a data item with correlated noise, whose whitened
        # residuals mix the values
        if (reason := self.linear_form(keys, data)) is not None:
            return reason
        for key in keys:
            if data is not None and data.noise_correlation(key) is not None:
                return (
                    f"'{key}' has correlated noise, whose whitened residuals "
                    f"mix the values")
        return None

    def upper_limit(self, key: str) -> UpperLimit | None:
        """
        Return the detection limit below which the data item of the
        given name is where it is masked, and the noise there, if given.
        """
        return self._upper_limits.get(key)

    def fitted_noise(self) -> dict[str, FittedNoise]:
        """
        Return how the noise of data items is fitted, by name, for those
        whose noise is fitted.
        """
        return dict(self._fitted_noise)

    def white_floor(self) -> float:
        """
        Return the share of the variance of correlated noise taken as
        white.
        """
        return self._white_floor


class LikelihoodUser(Likelihood):
    """
    A likelihood given by a Python function (as BayesianBBarolo's
    log_like). The objective calls it on the host at each evaluation,
    for each data item of the observation: func(item, data, model,
    error, mask, params), with item the name of the item
    (e.g. 'moment1'), data and model arrays of its shape (the model NaN
    where a value is missing), error its errors (None without) and mask
    its mask (values where it is 0 do not count), and params the values
    of the parameters of the likelihood (a dict, by their names in it).
    The data, errors and mask are those of the dataset, read-only (copy
    them to change them). It returns, by its form:

    - 'residuals': the residual r of each value (an array of the shape
      of the data), of the log-likelihood -r^2 / 2 (e.g.
      (model - data) / error for Gaussian noise;
      sign(x) sqrt(2 log(1 + x^2)) of x = (model - data) / s for Cauchy
      noise of the scale s), which the objective takes as those of
      LikelihoodGauss (times the weights of the model and of the data
      mask); every fitter takes them;
    - 'log_likelihood': the log-likelihood of the item (a number, of the
      values its mask keeps); the chi-square of the item is -2 log L,
      and least squares do not take it (they need residuals).

    It has none of the options of LikelihoodGauss (fitted noise, upper
    limits, missing_residual; correlated noise is not whitened), and
    solves no flux scales (see ObservationSky): its function does what
    it needs, and takes the values missing from the model.

    Configurations give the function by a Python file and its name
    (see from_file); one made from a function in Python has no
    configuration (see dump).

    Parameters
    ----------
    func : Callable
        The function.
    form : {'residuals', 'log_likelihood'}
        What the function returns.
    params : Sequence of str, optional
        The names of the parameters of the likelihood, which its
        observation names (see with_prefix).

    Raises
    ------
    ValueError
        If the names of the parameters are not valid or repeat.
    """

    config_constructors = ('from_file',)

    config_titles = dict(
        file='File', func='Function', form='Returns',
        params='Parameters')

    @staticmethod
    def type() -> str:
        return 'user'

    @staticmethod
    def type_title() -> str:
        return 'Python function'

    def dump(self) -> dict[str, Any]:
        if self._source is None:
            raise TypeError(
                "the likelihood was made from a Python function, which has "
                "no configuration; make it from a file (see "
                "LikelihoodUser.from_file)")
        file, func = self._source
        return dict(
            type=self.type(), file=file, func=func, form=self._form,
            params=list(self._params))

    @classmethod
    def from_file(
            cls,
            file: FilePath,
            func: str,
            form: _Form,
            params: Sequence[str] = ()
    ) -> Self:
        """
        Make a likelihood of a function of a Python file.

        Parameters
        ----------
        file : str
            The Python file that defines the function.
        func : str
            The name of the function.
        form : {'residuals', 'log_likelihood'}
            What the function returns.
        params : Sequence of str, optional
            The names of the parameters of the likelihood.

        Returns
        -------
        LikelihoodUser
            The likelihood.

        Raises
        ------
        ValueError
            If the file cannot be run or does not define the function,
            or the names of the parameters are not valid or repeat.
        """
        check_options(LikelihoodUser.from_file, locals())
        try:
            function = funcutils.load_function_from_file(file, func)
        except RuntimeError as e:
            raise ValueError(str(e)) from e
        likelihood = cls(function, form, params)
        likelihood._source = (file, func)
        return likelihood

    def __init__(
            self,
            func: Callable[..., Any],
            form: _Form,
            params: Sequence[str] = ()
    ):
        check_options(LikelihoodUser.__init__, locals())
        check_names(params, 'parameters')
        self._func = func
        self._func_name = getattr(func, '__name__', repr(func))
        self._form = form
        self._params = tuple(params)
        # The file and the name of the function of one made from a
        # file: its configuration; see from_file and dump
        self._source: tuple[str, str] | None = None

    def form(self) -> _Form:
        """Return what its function returns: its form."""
        return self._form

    def gives_residuals(self) -> bool:
        return self._form == 'residuals'

    def pdescs(self) -> dict[str, ParamDesc]:
        return {f'{self._prefix}{name}': ParamScalarDesc(
                    title='User parameter',
                    desc="a parameter of the function of the likelihood")
                for name in self._params}

    def unit_noise_items(self, data: Dataset) -> list[str]:
        # Its function gives the noise of the values
        return []

    def takes_missing_values(self) -> bool:
        return True

    def evaluate(
            self,
            key: str,
            data: np.ndarray,
            model: np.ndarray,
            error: np.ndarray | None,
            mask: np.ndarray,
            params: ParamValues
    ) -> np.ndarray | float:
        """
        Return what its function returns for a data item, at the values
        of the parameters of the observation (prefixed): the residuals
        of its values, or its log-likelihood, by its form.

        Parameters
        ----------
        key : str
            The name of the data item.
        data, model : np.ndarray
            Its values and those of the model, of its shape.
        error : np.ndarray or None
            Its errors, if any.
        mask : np.ndarray
            Its mask.
        params : ParamValues
            The values of the parameters of the observation, prefixed.

        Returns
        -------
        np.ndarray or float
            The residuals, of the shape of the data, or the
            log-likelihood.

        Raises
        ------
        ValueError
            If the function returns residuals not of the shape of the
            data, or not one real log-likelihood.
        """
        values = {name: params[f'{self._prefix}{name}']
                  for name in self._params}
        result = self._func(key, data, model, error, mask, values)
        if self._form == 'residuals':
            residuals = np.asarray(result, dtype=float)
            if residuals.shape != data.shape:
                raise ValueError(
                    f"the function '{self._func_name}' of the likelihood "
                    f"returned residuals of shape {residuals.shape} for the "
                    f"data item '{key}' of shape {data.shape}")
            return residuals
        value = np.asarray(result)
        if value.ndim != 0:
            raise ValueError(
                f"the function '{self._func_name}' of the likelihood "
                f"returned {value.shape} values for the data item '{key}': "
                f"a log-likelihood is one number")
        if value.dtype.kind not in 'iuf':
            raise ValueError(
                f"the function '{self._func_name}' of the likelihood "
                f"returned a {type(result).__name__} for the data item "
                f"'{key}': a log-likelihood is a real number")
        return float(value)


likelihood_parser = TypedParser(
    Likelihood, [LikelihoodGauss, LikelihoodUser], family='likelihood',
    family_title='Likelihood')


class Likelihoods:
    """
    The likelihoods of the observations of a group
    (see ObservationGroup), with the data of each: how an objective
    compares the model of each observation with data with them
    (see Objective). The observations never hold data: each is
    made for its data (see Observation.from_data), and the data are
    checked against it once here, as its model is compared with them
    (see Observation.compared_data).

    They are one likelihood for every observation, or likelihoods by
    observation name, which need a name of each observation with data (a
    position would change with the order of the observations): those of
    the observations with data that they leave out are Gaussian
    (LikelihoodGauss()), as are all of them by default. In a
    configuration, one likelihood is a dictionary with its type, and
    likelihoods by name a dictionary of them (see the examples).

    They are those of the observations with data, which an objective
    compares; of a setup of mock data (mocked), those of every
    observation, which the fits of its mock data compare
    (see draw_mocks), with or without data. The likelihood of each is
    checked against its data (see Likelihood.check), without data as far
    as its data items tell, and so is one given for another observation
    without data (which it compares once it has data). The parameters of
    the likelihood of an observation (e.g. those of a fitted noise,
    see LikelihoodGauss) are those of the likelihoods of the
    observations compared (see pdescs), named after it,
    '{name}_noise_scale_{item}' (see Likelihood.with_prefix; the
    observation then needs a name), in the units of its data, if it has
    data.

    Parameters
    ----------
    group : ObservationGroup
        The group.
    datasets : Dataset or Sequence, optional
        The data of each observation of the group, in their order, None
        for one without (e.g. one that predicts a band without data), or
        those of the only one; no data by default (e.g. a setup of mock
        data).
    likelihoods : Likelihood or Mapping of str to Likelihood, optional
        One likelihood for every observation, or likelihoods by
        observation name; Gaussian by default.
    mocked : bool, optional
        Whether they are those of a setup of mock data
        (see draw_mocks), of every observation; False by default.

    Raises
    ------
    ValueError
        If there is not one dataset (or None) for each observation, a
        dataset is not of its observation
        (see Observation.compared_data), the likelihoods by name name
        unknown observations, or an observation compared has no name; or
        a likelihood has parameters but its observation no name, does
        not suit its observation (see Likelihood.check), takes no values
        missing from a model that can have them
        (see Observation.model_can_have_missing_values; e.g. a Gaussian
        without missing_residual), or has parameters of the names of
        parameters of the group.

    Examples
    --------
    One likelihood for every observation:

    .. code-block:: yaml

        likelihoods:
          type: gauss
          missing_residual: 3

    Likelihoods by observation name (the observations left out are
    Gaussian):

    .. code-block:: yaml

        likelihoods:
          halpha:
            type: gauss
            missing_residual: 3
            fitted_noise:
              moment1:
                jitter: true
          hi:
            type: gauss
            weights: 2
    """

    def __init__(
            self,
            group: ObservationGroup,
            datasets: Dataset | Sequence[Dataset | None] | None = None,
            likelihoods: Likelihood | Mapping[str, Likelihood] | None = None,
            mocked: bool = False
    ):
        observations = group.observations()
        datasets = (
            (None,) * len(observations) if datasets is None
            else iterutils.tuplify(datasets))
        if len(datasets) != len(observations):
            raise ValueError(
                f"the group has {len(observations)} observations, and there "
                f"are {len(datasets)} datasets: give one for each, in their "
                f"order (None for one without data)")
        # The data of each, as its model is compared with them
        self._datasets = tuple(
            None if dataset is None else observation.compared_data(dataset)
            for observation, dataset in zip(observations, datasets))
        # The observations compared: with data, or all of a setup of
        # mock data, whose fits compare its mock data of every
        # observation
        compared = (
            tuple(range(len(observations))) if mocked
            else self.observations())
        by_name = isinstance(likelihoods, Mapping)
        given = {} if likelihoods is None else group.per_observation(
            likelihoods, 'likelihoods', compared, complete=False)
        self._group = group
        self._given = dict(likelihoods) if by_name else likelihoods
        self._mocked = mocked
        self._compared = compared
        # The likelihood of each observation compared, or given one, by
        # index, with the names of its parameters (see with_prefix)
        self._likelihoods: dict[int, Likelihood] = {}
        for i, observation in enumerate(observations):
            if i not in given and i not in compared:
                continue
            # The errors of one given by name are at its name; those of
            # the others name their observation
            named = by_name and i in given
            with config_path(*((observation.name(),) if named else ())):
                self._likelihoods[i] = _bound(
                    given.get(i, LikelihoodGauss()), observation,
                    self._datasets[i],
                    None if named or len(observations) == 1 else i)
        if repeated := sorted(self.pdescs().keys() & group.pdescs().keys()):
            raise ValueError(
                f"the parameters of the likelihoods have the names of "
                f"parameters of the group: {repeated}; rename the "
                f"observations")

    def group(self) -> ObservationGroup:
        """Return the group."""
        return self._group

    def given(self) -> Likelihood | dict[str, Likelihood] | None:
        """
        Return the likelihoods as given: one for every observation, by
        observation name (a new dict), or None (the Gaussian for all).
        """
        given = self._given
        return dict(given) if isinstance(given, dict) else given

    def mocked(self) -> bool:
        """
        Check whether they are those of a setup of mock data, of every
        observation.
        """
        return self._mocked

    def datasets(self) -> tuple[Dataset | None, ...]:
        """
        Return the data of each observation of the group, in their
        order, as their models are compared with them
        (see Observation.compared_data); None for one without data.
        """
        return self._datasets

    def observations(self) -> tuple[int, ...]:
        """
        Return the observations with data, by index: those whose models
        an objective compares with their data.
        """
        return tuple(
            i for i, dataset in enumerate(self._datasets)
            if dataset is not None)

    def compared(self) -> tuple[int, ...]:
        """
        Return the observations compared, by index: those with data, or
        all of a setup of mock data (see mocked), whose fits compare its
        mock data of every observation.
        """
        return self._compared

    def of(self, index: int) -> Likelihood:
        """
        Return the likelihood of the observation of the given index,
        with the names of its parameters (see Likelihood.with_prefix):
        of one compared, or given one.

        Raises
        ------
        KeyError
            If the observation has none.
        """
        return self._likelihoods[index]

    def items(self) -> Iterator[tuple[int, Likelihood]]:
        """
        Yield the likelihood of each observation with data, with its
        index (see observations and of).
        """
        for i in self.observations():
            yield i, self._likelihoods[i]

    def pdescs(self) -> dict[str, ParamDesc]:
        """
        Return the parameters of the likelihoods of the observations
        compared (e.g. '{name}_noise_scale_{item}' of a fitted noise,
        see LikelihoodGauss): with the units that their data give them
        (see Likelihood.param_units), and without units without data
        (e.g. of a setup of mock data, whose mock data give them
        theirs).
        """
        pdescs = {}
        for i in self._compared:
            likelihood = self._likelihoods[i]
            dataset = self._datasets[i]
            pdescs |= pdescs_with_units(
                likelihood.pdescs(),
                {} if dataset is None else likelihood.param_units(dataset))
        return pdescs

    def with_datasets(
            self,
            group: ObservationGroup,
            datasets: Dataset | Sequence[Dataset | None]
    ) -> Likelihoods:
        """
        Return the likelihoods as given of another group of the same
        observations made for other data
        (see ObservationGroup.for_datasets), with those data, checked
        against them, of a setup of mock data if they are.

        Parameters
        ----------
        group : ObservationGroup
            The other group.
        datasets : Dataset or Sequence
            The data of each observation, in their order, None for one
            without, or those of the only one.

        Returns
        -------
        Likelihoods
            The likelihoods.
        """
        return Likelihoods(group, datasets, self._given, self._mocked)


def channel_mask(dataset: Dataset, key: str) -> np.ndarray:
    """
    Return the mask of a data item of a dataset by its channels, as the
    whitening of correlated noise takes it (see Whitening): of shape
    (nchannels, ...), of its channels (the spectral axis, the first of
    data in numpy order; one for data without a spectral axis, e.g. an
    image) by its positions (the others: the pixels of the sky, the
    positions along a slit, or the regions).

    Parameters
    ----------
    dataset : Dataset
        The dataset.
    key : str
        The data item.

    Returns
    -------
    np.ndarray
        The mask.
    """
    mask = dataset[key].mask()
    return mask if dataset.spectral_axis is not None else mask[None]


def correlated_pixels(
        key: str, mask: np.ndarray, spatial: bool
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the positions (e.g. the pixels of the sky) and the channels
    that a data item whose noise is correlated keeps (see Whitening), of
    its mask.

    The mask must keep whole spectra: the same positions in every
    channel that it keeps (those it masks everywhere, e.g. a blank
    plane, are left out).

    Parameters
    ----------
    key : str
        The name of the data item.
    mask : np.ndarray
        Its mask, of its channels by its positions (see channel_mask).
    spatial : bool
        Whether its noise is correlated on the sky, whose dense matrix
        allows at most MAX_CORRELATED_PIXELS pixels.

    Returns
    -------
    pixels : np.ndarray
        The flat indices of the positions it keeps.
    channels : np.ndarray
        The indices of the channels it keeps (0 without a spectral
        axis).

    Raises
    ------
    ValueError
        If its mask does not keep whole spectra, or keeps too many
        pixels of noise correlated on the sky.
    """
    planes = mask.reshape(mask.shape[0], -1) != 0
    pixels = np.any(planes, axis=0)
    channels = np.any(planes, axis=1)
    if not np.array_equal(planes, channels[:, None] & pixels):
        raise ValueError(
            f"the noise of '{key}' is correlated, so its mask must keep "
            f"whole spectra (the same positions in every channel it keeps, "
            f"e.g. not a mask of the emission); it does not. The option "
            f"mask_whole_spectra of the data masks every spectrum with a "
            f"masked channel, but for the channels masked in every "
            f"spectrum, which it leaves out")
    pixels = np.flatnonzero(pixels)
    if spatial and pixels.size > MAX_CORRELATED_PIXELS:
        raise ValueError(
            f"the noise of '{key}' is correlated on the sky over "
            f"{pixels.size} pixels; at most {MAX_CORRELATED_PIXELS} can be "
            f"(mask more of them)")
    return pixels, np.flatnonzero(channels)


def _check_errors_differ(key: str, data: Dataset) -> None:
    """
    Raise ValueError unless the values of a data item whose scale and
    jitter of the noise are fitted have errors that differ (with equal
    errors, or none, the two are one).
    """
    error = data[key].error()
    used = None if error is None else error[data[key].mask() != 0]
    if used is None or used.size == 0 or np.all(used == used[0]):
        raise InputError(
            f"the scale and the jitter of the noise of '{key}' cannot both "
            f"be fitted: its errors are all equal, or it has none, so only "
            f"(scale error)^2 + jitter^2 counts; fit one of them",
            ['fitted_noise'])


def _check_noise(key: str, noise: FittedNoise) -> None:
    """
    Raise ValueError unless the fitted noise of a data item fits its
    scale, its jitter or both, and has scale_min with the scale, and
    only with it.
    """
    if not (noise.scale or noise.jitter):
        raise InputError(
            f"of the noise of '{key}', fit the scale, the jitter, or both",
            ['fitted_noise'])
    if noise.scale != (noise.scale_min is not None):
        raise InputError(
            f"of the noise of '{key}', 'scale_min' (the smallest scale of "
            f"its errors, e.g. 0.01) goes with 'scale', and only with it",
            ['fitted_noise'])


def _record_config(record: NamedTuple) -> dict[str, Any]:
    """
    Return the configuration of a record: its fields that are not None.
    """
    return {k: v for k, v in record._asdict().items() if v is not None}


def _bound(
        likelihood: Likelihood,
        observation: Observation,
        dataset: Dataset | None,
        index: int | None
) -> Likelihood:
    """
    Return the likelihood of an observation checked against it and its
    data, if any (see Likelihoods), with the names of its parameters, of
    the name of the observation (see Likelihood.with_prefix). The errors
    name the observation, of the given index, if given (e.g. of one
    likelihood for several observations; those given by name are at its
    name in the configuration).
    """
    name = observation.name()
    try:
        likelihood.check(observation.keys(), dataset)
        if name is None and likelihood.pdescs():
            raise ValueError(
                "a likelihood with parameters (e.g. a fitted noise) needs a "
                "name of its observation, which names them (e.g. "
                "'{name}_noise_scale_moment1')")
        if (observation.model_can_have_missing_values()
                and not likelihood.takes_missing_values()):
            raise InputError(
                "the model of the observation can have no value where the "
                "data have one (e.g. the velocity of a spectrum below the "
                "flux_floor): give the residual of such a value, in errors "
                "(e.g. 3)", ['missing_residual'])
    except ValueError as e:
        if index is None:
            raise
        message = e.message if isinstance(e, InputError) else str(e)
        raise InputError(
            f"{_observation_named(name, index)}: {message}",
            error_location(e)[0]) from e
    return likelihood.with_prefix('' if name is None else f'{name}_')


def _observation_named(name: str | None, index: int) -> str:
    """
    Return how messages name an observation: by its name, or by its
    index in its group without one (e.g. "observation 'halpha'",
    "observation 0").
    """
    if name is None:
        return f"observation {index}"
    return f"observation {name!r}"
