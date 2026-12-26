"""
The scipy least-squares fitter.
"""

import typing
from typing import Annotated, Any, Literal, TypeAlias

import numpy as np
import scipy.optimize
from annotated_types import Gt
from pydantic import PositiveInt

from gbkfit.config import Choices, Seed, check_options, config_path
from gbkfit.fitting.base import Bounds, FitRun, Fitter, FitterInfo
from gbkfit.fitting.fitters._detail import (
    LeastSquaresFunctions, inside_bounds, relative_steps, run_to_best)
from gbkfit.fitting.fitparams import FitParam, FitParamLeastSquares
from gbkfit.fitting.problem import FitProblem
from gbkfit.fitting.uncertainty import (
    UncertaintyOptions, finite_difference_steps)


__all__ = [
    'FitterScipyLeastSquares'
]


# The options of the method, of the finite differences, of the scale of
# the values (besides numbers), and of the loss
_Method: TypeAlias = Annotated[Literal['trf', 'dogbox', 'lm'], Choices(
    trf='Trust region reflective', dogbox='Dogbox',
    lm='Levenberg-Marquardt')]
_Jac: TypeAlias = Annotated[Literal['2-point', '3-point'], Choices({
    '2-point': 'Forward differences', '3-point': 'Central differences'})]
_XScale: TypeAlias = Annotated[Literal['jac'], Choices(jac='By the Jacobian')]
_Loss: TypeAlias = Annotated[
    Literal['linear', 'soft_l1', 'huber', 'cauchy', 'arctan'], Choices(
        linear='Linear (least squares)', soft_l1='Soft L1', huber='Huber',
        cauchy='Cauchy', arctan='Arctangent')]


class FitterScipyLeastSquares(Fitter):
    """
    Least squares with scipy: trust region reflective, dogbox or
    Levenberg-Marquardt. The methods are those of
    scipy.optimize.least_squares: trust region reflective ('trf', with
    bounds), dogbox, or Levenberg-Marquardt ('lm': MINPACK, whose bounds
    are applied by a map of the values, as lmfit does). The Jacobian is
    by finite differences; with the linear loss, the method runs again
    from a point of them that is better than where it stopped
    (see run_to_best).

    The free elements take a value (where to start), and optional min,
    max, a Gaussian or uniform prior, and step (see
    FitParamLeastSquares; the option step of the fitter is the default).

    Parameters
    ----------
    method : {'trf', 'dogbox', 'lm'}, optional
        The method.
    jac : {'2-point', '3-point'}, optional
        The finite differences: forward, or central (twice the cost).
    x_scale : float or 'jac', optional
        The scale of the values: a number, or 'jac' to scale each by the
        norm of its Jacobian column, as MINPACK does (by default,
        scipy's: 1 for 'trf' and 'dogbox', 'jac' for 'lm').
    loss : {'linear', 'soft_l1', 'huber', 'cauchy', 'arctan'}, optional
        The loss of the residuals ('linear' for least squares; the
        others are robust to outliers, with the scale f_scale; not with
        'lm').
    f_scale : float, optional
        The residual at which robust losses start to differ.
    max_nfev : int, optional
        The most evaluations of the residuals by a run of the method,
        not counting those of the Jacobians (by default, scipy's).
    ftol, xtol, gtol : float, optional
        The tolerances of the relative change of the cost, of the
        values, and of the gradient.
    step : float, optional
        The relative step of the finite differences (by default, the
        square root, or the cube root for '3-point', of the precision of
        the models). GBKFIT computes the Jacobian: scipy's steps fall
        back to a step for float64 models at 0.
    seed : int, optional
        The seed of the Laplace samples.
    uncertainty : UncertaintyOptions, optional
        How to work out the uncertainty of the solution.

    Raises
    ------
    ValueError
        If a number is not positive, or 'lm' is given a robust loss.

    References
    ----------
    Branch, M. A., Coleman, T. F., & Li, Y. 1999, SIAM J. Sci. Comput.,
        21, 1 (trust region reflective)
    More, J. J. 1978, Lecture Notes in Math., 630, 105
        (Levenberg-Marquardt)
    Voglis, C., & Lagaris, I. E. 2004, WSEAS Int. Conf. on Applied
        Mathematics (dogbox)
    """

    info = FitterInfo(
        'least_squares', needs=('residuals',),
        fit_param_class=FitParamLeastSquares)

    config_titles = dict(
        method='Method',
        jac='Finite differences',
        x_scale='Scale of the values',
        loss='Loss',
        f_scale='Scale of the loss',
        max_nfev='Most evaluations',
        ftol='Tolerance of the cost',
        xtol='Tolerance of the values',
        gtol='Tolerance of the gradient',
        step='Step of the differences')

    @staticmethod
    def type() -> str:
        return 'scipy.least_squares'

    @staticmethod
    def type_title() -> str:
        return 'SciPy least squares'

    def libraries(self) -> tuple[str, ...]:
        return ()

    def dump(self) -> dict[str, Any]:
        return dict(
            type=self.type(), method=self._method, jac=self._jac,
            x_scale=self._x_scale, loss=self._loss, f_scale=self._f_scale,
            max_nfev=self._max_nfev, ftol=self._ftol, xtol=self._xtol,
            gtol=self._gtol, step=self._step) | self.dump_common()

    def __init__(
            self,
            method: _Method = 'trf',
            jac: _Jac = '2-point',
            x_scale: Annotated[float, Gt(0)] | _XScale | None = None,
            loss: _Loss = 'linear',
            f_scale: Annotated[float, Gt(0)] = 1.0,
            max_nfev: PositiveInt | None = None,
            ftol: Annotated[float, Gt(0)] = 1e-8,
            xtol: Annotated[float, Gt(0)] = 1e-8,
            gtol: Annotated[float, Gt(0)] = 1e-8,
            step: Annotated[float, Gt(0)] | None = None,
            seed: Seed = 0,
            uncertainty: UncertaintyOptions | None = None
    ):
        check_options(FitterScipyLeastSquares.__init__, locals())
        super().__init__(seed, uncertainty)
        if method == 'lm' and loss != 'linear':
            with config_path('loss'):
                raise ValueError(
                    f"method 'lm' takes only the 'linear' loss; it is "
                    f"{loss!r}")
        self._method = method
        self._jac = jac
        self._x_scale = x_scale
        self._loss = loss
        self._f_scale = f_scale
        self._max_nfev = max_nfev
        self._ftol = ftol
        self._xtol = xtol
        self._gtol = gtol
        self._step = step

    def _tuning(self) -> dict[str, Any]:
        return {} if self._step is None else dict(step=self._step)

    def _run(
            self,
            problem: FitProblem,
            fit_params: list[FitParam],
            rng: np.random.Generator
    ) -> FitRun:
        params = typing.cast(list[FitParamLeastSquares], fit_params)
        x0 = np.array([p.value() for p in params])
        lower, upper, scales = Bounds.of(params)
        scheme: Literal['forward', 'central'] = (
            'central' if self._jac == '3-point' else 'forward')
        steps = relative_steps(params, problem.precision(), scheme)
        options: dict[str, Any] = dict(
            method=self._method, x_scale=self._x_scale, loss=self._loss,
            f_scale=self._f_scale, max_nfev=self._max_nfev, ftol=self._ftol,
            xtol=self._xtol, gtol=self._gtol)

        def run(start: np.ndarray) -> FitRun:
            # A start on a bound does not move: the map of bounded
            # values of 'lm' is flat there, and TRF's first steps are
            # tiny
            start = inside_bounds(
                start, lower, upper,
                finite_difference_steps(start, scales, steps))
            # The residuals are new arrays each call, which scipy needs
            # (it keeps those of earlier calls; scipy issue #11493)
            if self._method == 'lm':
                # 'lm' takes no bounds: it works on unbounded internal
                # values
                transform = _BoundsTransform(lower, upper)
                unbounded = np.full_like(start, np.inf)
                functions = LeastSquaresFunctions(
                    lambda ps: problem.residuals_batch(
                        [transform.to_bounded(p) for p in ps]),
                    -unbounded, unbounded, transform.internal_scales(scales),
                    scheme, steps, problem.names(), takes_bad_points=False)
                result = scipy.optimize.least_squares(
                    functions.residuals, transform.to_internal(start),
                    jac=functions.jacobian, **options)
                x = transform.to_bounded(result.x)
            else:
                functions = LeastSquaresFunctions(
                    problem.residuals_batch, lower, upper, scales, scheme,
                    steps, problem.names())
                result = scipy.optimize.least_squares(
                    functions.residuals, start, jac=functions.jacobian,
                    bounds=(lower, upper), **options)
                x = result.x
            return FitRun(
                solutions=[x], success=bool(result.success),
                message=str(result.message),
                diagnostics=dict(status=int(result.status)), raw=result)

        # The best point is that of the least sum of squares, which a
        # robust loss does not minimise
        return (run_to_best(problem, run, x0) if self._loss == 'linear'
                else run(x0))


class _BoundsTransform:
    """
    The map from unbounded internal values to bounded ones (as MINUIT
    and lmfit do), for the 'lm' method, which takes no bounds:
    x = lo + (sin(p) + 1) (hi - lo) / 2 with both bounds, and
    x = lo - 1 + sqrt(p^2 + 1) (or hi + 1 - sqrt(p^2 + 1)) with one.
    """

    def __init__(self, lower: np.ndarray, upper: np.ndarray):
        self._lower = lower
        self._upper = upper
        self._both = np.isfinite(lower) & np.isfinite(upper)
        self._low = np.isfinite(lower) & ~self._both
        self._high = np.isfinite(upper) & ~self._both

    def to_bounded(self, p: np.ndarray) -> np.ndarray:
        """Return the bounded values of internal ones."""
        lo, hi = self._lower, self._upper
        x = p.copy()
        x[self._both] = (lo + (np.sin(p) + 1) * (hi - lo) / 2)[self._both]
        x[self._low] = (lo - 1 + np.sqrt(p * p + 1))[self._low]
        x[self._high] = (hi + 1 - np.sqrt(p * p + 1))[self._high]
        return x

    def to_internal(self, x: np.ndarray) -> np.ndarray:
        """Return the internal values of bounded ones."""
        lo, hi = self._lower, self._upper
        with np.errstate(invalid='ignore', divide='ignore'):
            p = x.copy()
            p[self._both] = np.arcsin(
                np.clip(2 * (x - lo) / (hi - lo) - 1, -1, 1))[self._both]
            p[self._low] = np.sqrt((x - lo + 1) ** 2 - 1)[self._low]
            p[self._high] = np.sqrt((hi - x + 1) ** 2 - 1)[self._high]
        return p

    def internal_scales(self, scales: np.ndarray) -> np.ndarray:
        """
        Return the typical scales of the internal values of values of
        these scales: theirs, but 1 for values with both bounds (whose
        internal values are angles).
        """
        return np.where(self._both, 1.0, scales)
