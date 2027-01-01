"""
The solves of parameters: how the values of solved elements are worked
out at each evaluation, rather than fitted.

An element of a parameter that the model is linear in (e.g. a scale of
the flux of an observation) can be solved: the objective compares the
model with the data, and the solve of the element gives its best value
from the sums of that comparison, under its prior (see Solve).
"""

import abc
import math
import typing
from collections.abc import Callable, Sequence
from typing import Annotated, Literal, NamedTuple, TypeAlias

import numpy as np
import scipy.linalg
import scipy.optimize
import scipy.special
from pydantic import FiniteFloat

from gbkfit.config import (
    Choices, FinitePositive, InputError, TypedParser, TypedSerializable,
    check_options)
from .errors import ModelEvaluationError


__all__ = [
    'LIKELIHOODS',
    'GaussianPrior',
    'Solution',
    'Solve',
    'SolveGauss',
    'SolveLikelihood',
    'check_together',
    'solve_parser',
    'solve_together',
    'solve_together_rows'
]


# What the log-likelihood takes of solved values (see Solve): their
# integral under their prior, or their best values (the profile)
LIKELIHOODS = ('integrated', 'profiled')
SolveLikelihood: TypeAlias = Annotated[Literal[LIKELIHOODS], Choices(
    integrated='Integrated over the prior',
    profiled='Profiled (best values)')]

# The most Newton steps of solve_together_rows, and the relative change
# of its dual below which it is rounding (of sums of many terms)
_ROWS_MAX_STEPS = 100
_ROWS_ROUNDING = 1e-14
# The gradient of the dual of solve_together_rows, relative to its
# target, below which it is 0 to rounding; and the backtracking of its
# steps: the share of the decrease of the slope that a step must give
# (Armijo), and the shortest step
_ROWS_GRADIENT = 1e-12
_ROWS_ARMIJO = 1e-4
_ROWS_MIN_STEP = 1e-10
# The tolerance of ln(std) chosen by AICp (see SolveGauss)
_AICP_TOLERANCE = 1e-3


class Solution(NamedTuple):
    """
    What a solve gives at an evaluation (see Solve): the solved values,
    the residuals of their prior (one for each value, flat), which count
    in the chi-square, the term of the log-likelihood beyond -chi2 / 2
    (of the values integrated out under their prior; 0 when profiled),
    and the effective number of the values in the degrees of freedom.
    """
    values: np.ndarray
    residuals: np.ndarray
    log_term: float
    m_eff: float


class GaussianPrior(NamedTuple):
    """
    The Gaussian prior of solved values (see Solve.gaussian_prior): its
    mean, its standard deviation (None if AICp chooses it), the range
    that AICp chooses it from (None without), and the minimum of the
    values (None without).
    """
    mean: float
    std: float | None
    std_aicp: tuple[float, float] | None
    minimum: float | None


class Solve(TypedSerializable, abc.ABC):
    """
    How the values of elements of parameters that the model is linear in
    (e.g. a scale of the flux of the model) are solved at each
    evaluation of an objective, rather than fitted: the best values for
    the data under their prior, from the sums of the comparison of the
    model with the data, each alone (solve) or together, where their
    parts of the model fall on the same data (solve_coupled). Optimizers
    take the best values, with the residuals of their prior; the
    log-likelihood takes the values integrated out under their prior
    ('integrated'), or at their best values ('profiled': the profile
    likelihood, e.g. where no exact integral exists).

    Each solved value counts in the degrees of freedom by how much the
    data decide it, its effective number: the trace of the hat matrix of
    the values (how much each data value pulls its own fitted value), 1
    for a value that the data decide, 0 for one that its prior decides,
    or that is at its minimum. The residuals of its prior are not of the
    data: they count in the chi-square, but not in the degrees of
    freedom.

    Solves of the same options are equal (e.g. those of copies of the
    parameters; see ParamSpace.with_values).
    """

    def __eq__(self, other: object) -> bool:
        return (type(other) is type(self)
                and typing.cast(Solve, other).dump() == self.dump())

    def __hash__(self) -> int:
        return hash((type(self), repr(self.dump())))

    @abc.abstractmethod
    def likelihood(self) -> SolveLikelihood:
        """
        Return what the log-likelihood takes of the solved values:
        'integrated' or 'profiled' (see Solve).
        """

    @abc.abstractmethod
    def solve(
            self, a: np.ndarray, b: np.ndarray, floor: float = 0.0
    ) -> Solution:
        """
        Return the solved values of the sums of their values, each value
        alone,

            A = sum w m^2,
            B = sum w m d,

        over the values that each scales (m the model, d the data and w
        the weight of the value in the chi-square), under their prior
        times exp(-f x^2 / 2) of a floor f of A: a value whose A is far
        below the floor goes to 0, and one whose A is far above does not
        feel it (e.g. for a model that is only rounding; see
        ScaleBlock.solve).

        Parameters
        ----------
        a, b : np.ndarray
            The sums A and B, arrays of one shape, one of each per
            solved value.
        floor : float, optional
            The floor f of A, at least 0 (0 by default).

        Returns
        -------
        Solution
            The solved values.
        """

    @abc.abstractmethod
    def check_coupled(self, size: int) -> None:
        """
        Check that it can solve values together (see solve_coupled).

        Parameters
        ----------
        size : int
            The number of values.

        Raises
        ------
        ValueError
            If it cannot.
        """

    @abc.abstractmethod
    def solve_coupled(self, normal: np.ndarray, rhs: np.ndarray) -> Solution:
        """
        Return the solved values of the sums of their values, together:
        for the model m_0 + sum_k u_k m_k of the values u_k, the matrix
        N (K x K) and the vector b,

            N_kl = sum w m_k m_l,
            b_k = sum w m_k (d - m_0),

        over the data values.

        Parameters
        ----------
        normal, rhs : np.ndarray
            The matrix N and the vector b.

        Returns
        -------
        Solution
            The solved values.
        """

    @abc.abstractmethod
    def bounds(self) -> tuple[float, float]:
        """Return the smallest and the largest values it can give."""

    def default(self) -> float:
        """
        Return its value without data (e.g. of an evaluation of the
        model alone): that of sums of 0.
        """
        return float(self.solve(np.zeros(1), np.zeros(1)).values[0])

    def merit(self) -> str | None:
        """
        Return the merit that the fits of its values must minimise, if
        one; none here.
        """
        return None

    def gaussian_prior(self) -> GaussianPrior | None:
        """
        Return the Gaussian prior of its values, if they have one:
        values of Gaussian priors are solved together
        (see solve_together); none here.
        """
        return None


class SolveGauss(Solve):
    """
    Solved values whose prior is a Gaussian of a mean (mu) and a
    standard deviation (s), cut below a minimum (c), if any. Each value
    x times the model, of the sums A and B of its values, adds to the
    chi-square A x^2 - 2 B x (and a term without x) and the chi-square
    of its prior, (x - mu)^2 / s^2. With A' = A + 1/s^2 and
    B' = B + mu/s^2:

    - the best value is x = max(B' / A', c), and the residual of its
      prior (x - mu) / s; its effective number A / A' (0 at the
      minimum);
    - the log of the integral over x >= c of exp(-chi2(x) / 2) times the
      prior is, with chi2 at the best value, z = (B' - c A') / sqrt(A')
      and Phi the normal cdf (without a minimum, the terms of Phi are
      0):

          -chi2 / 2 + log(Phi(z) / (s sqrt(A') Phi((mu - c) / s)))
          + (z^2 / 2 if z < 0)

    A value whose values do not count in the chi-square (A = 0) is the
    mean, without a residual or a term.

    A floor f of A (see Solve.solve) makes the prior that Gaussian times
    exp(-f x^2 / 2), a Gaussian too: of mean mu / (1 + f s^2) and
    standard deviation s / sqrt(1 + f s^2), which take the places of mu
    and s above.

    Values solved together (see solve_coupled) are solved as
    solve_together solves those of several priors, all of one standard
    deviation s here; with a minimum, the integral has no exact formula
    (in more than one value): 'profiled' only.

    The standard deviation can instead be chosen at each evaluation, in
    a range (std_aicp), as the one of the least AICp of the data
    (Lipka & Thomas 2021; chi2 of the data alone, not of the prior, and
    m_eff the sum of the effective numbers of the values):

        AICp = chi2 + 2 m_eff

    the regularisation of the values that the data favour, e.g. of the
    weights of orbits at each mass. It is found by a bounded
    minimisation in ln(s), which changes smoothly with the data; the
    log-likelihood takes the values 'profiled' (the integral of a prior
    chosen by the data is not that of a prior).

    Parameters
    ----------
    mean : float
        The mean of the prior.
    std : float, optional
        The standard deviation of the prior, finite and positive; or
        else std_aicp.
    min : float, optional
        The smallest value (e.g. 0 for a scale of the flux); none by
        default.
    likelihood : {'integrated', 'profiled'}, optional
        What the log-likelihood takes of the values: 'integrated' (the
        default) or 'profiled' (see Solve).
    std_aicp : sequence of float, optional
        The range of the standard deviation chosen by AICp (two finite
        positive numbers, increasing), in place of std.

    Raises
    ------
    ValueError
        If not one of std and std_aicp is given, std_aicp is not
        two finite positive numbers, increasing, or the likelihood is
        'integrated' with std_aicp.

    References
    ----------
    Lipka M., Thomas J., 2021, MNRAS 504, 4599
    (doi:10.1093/mnras/stab1092)
    """

    @staticmethod
    def type() -> str:
        return 'gauss'

    @staticmethod
    def type_title() -> str:
        return 'Gaussian'

    def dump(self) -> dict[str, str | float | list[float]]:
        info: dict[str, str | float | list[float]] = dict(
            type=self.type(), mean=self._mean)
        if self._std_aicp is None:
            info.update(std=self._std)
        else:
            info.update(std_aicp=list(self._std_aicp))
        if self._minimum is not None:
            info.update(min=self._minimum)
        if self._likelihood != 'integrated':
            info.update(likelihood=self._likelihood)
        return info

    def __init__(
            self,
            mean: FiniteFloat,
            std: FinitePositive | None = None,
            min: FiniteFloat | None = None,
            likelihood: SolveLikelihood = 'integrated',
            std_aicp: Sequence[float] | None = None
    ):
        check_options(SolveGauss.__init__, locals())
        if (std is None) == (std_aicp is None):
            raise InputError(
                "a Gaussian solve has exactly one of std and std_aicp (a "
                "range of the standard deviation chosen by AICp)", ['std'])
        if std_aicp is not None:
            if not (len(std_aicp) == 2
                    and all(math.isfinite(s) and s > 0 for s in std_aicp)
                    and std_aicp[0] < std_aicp[1]):
                raise ValueError(
                    f"std_aicp must be two finite positive numbers, "
                    f"increasing; it is {std_aicp!r}")
            if likelihood != 'profiled':
                raise ValueError(
                    "values of a prior whose standard deviation AICp chooses "
                    "take the likelihood 'profiled'")
        self._mean = float(mean)
        self._std = None if std is None else float(std)
        self._std_aicp = (
            None if std_aicp is None else tuple(float(s) for s in std_aicp))
        self._minimum = None if min is None else float(min)
        self._likelihood = likelihood

    def likelihood(self) -> SolveLikelihood:
        return self._likelihood

    def bounds(self) -> tuple[float, float]:
        return -math.inf if self._minimum is None else self._minimum, math.inf

    def default(self) -> float:
        # The mean, at least the minimum, at any standard deviation: no
        # need to choose one by AICp
        return (self._mean if self._minimum is None
                else max(self._mean, self._minimum))

    def solve(
            self, a: np.ndarray, b: np.ndarray, floor: float = 0.0
    ) -> Solution:
        if self._std_aicp is not None:
            return _chosen(
                lambda std: self._solve_with(a, b, std, floor),
                self._std_aicp)
        return self._solve_with(a, b, self._std, floor)[0]

    def mean(self) -> float:
        """Return the mean of the prior."""
        return self._mean

    def std(self) -> float | None:
        """
        Return the standard deviation of the prior; None if it is chosen
        (see std_aicp).
        """
        return self._std

    def std_aicp(self) -> tuple[float, float] | None:
        """
        Return the range of the standard deviation chosen by AICp, if it
        is chosen.
        """
        return self._std_aicp

    def merit(self) -> str | None:
        # A prior chosen by the AICp at each evaluation is consistent
        # only in a fit that minimises the AICp: with the chi-square, a
        # fit would minimise a mix of both
        return None if self._std_aicp is None else 'aicp'

    def minimum(self) -> float | None:
        """Return the smallest value, if any."""
        return self._minimum

    def gaussian_prior(self) -> GaussianPrior:
        return GaussianPrior(
            self.mean(), self.std(), self.std_aicp(), self.minimum())

    def check_coupled(self, size: int) -> None:
        check_together([self], [size])

    def solve_coupled(self, normal: np.ndarray, rhs: np.ndarray) -> Solution:
        return solve_together([self], [len(rhs)], normal, rhs)

    def _solve_with(
            self, a: np.ndarray, b: np.ndarray, std: float, floor: float
    ) -> tuple[Solution, float]:
        """
        Return the solution of the sums at the standard deviation std
        and the floor of A (see SolveGauss), and the chi-square of the
        data (but a term without the values).
        """
        mean, minimum = self._mean, self._minimum
        precision = 1 / std ** 2
        if floor > 0:
            # The prior times exp(-floor x^2 / 2): the Gaussian of the
            # two precisions added
            mean = mean * precision / (precision + floor)
            precision += floor
            std = 1 / math.sqrt(precision)
        a_prior, b_prior = a + precision, b + mean * precision
        values = b_prior / a_prior
        # The effective number of each value: the share of a_prior of
        # its data, a / a_prior; none at its minimum, which its data do
        # not set
        free = np.ones(values.shape, dtype=bool)
        if minimum is not None:
            free = values > minimum
            values = np.maximum(values, minimum)
        m_eff = float(np.sum(np.where(free, a / a_prior, 0.0)))
        log_term = 0.0
        if self._likelihood == 'integrated':
            terms = -np.log(std * np.sqrt(a_prior))
            if minimum is not None:
                z = (b_prior - minimum * a_prior) / np.sqrt(a_prior)
                terms = (
                    np.where(z < 0, 0.5 * z ** 2, 0.0)
                    + scipy.special.log_ndtr(z) + terms
                    - scipy.special.log_ndtr((mean - minimum) / std))
            log_term = float(np.sum(terms))
        chi2 = float(np.sum(a * values ** 2 - 2 * b * values))
        return Solution(
            values, ((values - mean) / std).ravel(), log_term, m_eff), chi2


class _RowsSolver:
    """
    The values of solve_together_rows at a standard deviation of the
    priors: theirs, once, or one of all of them after another
    (see _chosen_together). Each of the latter starts from the solution
    of the last one: its dual y, its values above their minimum F (most
    stay so), and their matrix A_F B_F A_F^T (B the variances of the
    priors at a standard deviation of 1), which the standard deviation
    only scales. The matrix of new values F comes from that of the last
    ones, or from that of all values (kept) without the others, or anew:
    whichever takes the fewest columns (e.g. thousands change between
    distant standard deviations, but few values are at their minimum).
    """

    def __init__(
            self,
            solves: Sequence[Solve],
            sizes: Sequence[int],
            rows: np.ndarray,
            target: np.ndarray,
            ndata: int | None
    ):
        self._solves = solves
        self._sizes = sizes
        self._rows = rows
        self._target = target
        self._ndata = ndata
        # The solution of the last standard deviation of all priors: its
        # dual, its free values and their matrix (None before one)
        self._last: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        # The matrix of all values, and its variances B (None before
        # one)
        self._all: tuple[np.ndarray, np.ndarray] | None = None

    def solve(self, std: float | None) -> tuple[Solution, float]:
        """
        Return the values at the standard deviation std of all priors
        (theirs if None), and the chi-square of the rows of the data.
        """
        mean, stds, lower = _priors(self._solves, self._sizes, std)
        values, factor = self._newton(mean, stds, lower, std)
        log_term = 0.0
        if self._solves[0].likelihood() == 'integrated':
            log_term = -float(np.sum(np.log(np.diag(factor[0]))))
        counted = len(self._target) if self._ndata is None else self._ndata
        diagonal = _inverse_diagonal(factor)
        m_eff = counted - float(np.sum(diagonal[:counted]))
        residuals = self._rows[:counted] @ values - self._target[:counted]
        solution = Solution(
            values, (values - mean) / stds, log_term, m_eff)
        return solution, float(residuals @ residuals)

    def _newton(
            self,
            mean: np.ndarray,
            stds: np.ndarray,
            lower: np.ndarray,
            std: float | None
    ) -> tuple[np.ndarray, tuple[np.ndarray, bool]]:
        """
        Return the best values, of priors of the given means, standard
        deviations and minima, by Newton steps on their dual y; and the
        Cholesky factor of the Newton matrix at them. With one standard
        deviation std of all priors, from the last solution, if any,
        which this one replaces.
        """
        rows, target = self._rows, self._target
        # The variances: scale times those of a scale of 1, base
        # Exactly 1 with one standard deviation of all priors, so that
        # the matrix of all values is made once for all of them
        scale = 1.0 if std is None else std ** 2
        base = stds ** 2 if std is None else np.ones(len(stds))
        variance = scale * base

        def dual(y: np.ndarray) -> tuple[float, np.ndarray]:
            # The dual, as a minimum, and the values of y: ||y||^2 / 2
            # + sum G_k((A^T y)_k) - t^T y, G_k(s) = max over u >= c_k
            # of u s
            # - (u - mu_k)^2 / (2 s_k^2), convex, whose derivative is
            # u_k(s)
            slopes = rows.T @ y
            values = np.maximum(lower, mean + variance * slopes)
            conjugates = (
                values * slopes - (values - mean) ** 2 / (2 * variance))
            return float(y @ y / 2 + np.sum(conjugates) - target @ y), values

        identity = np.eye(len(target))
        factor = None
        if std is not None and self._last is not None:
            y, free, gram = self._last
        else:
            # From the solution without the minimum, all values free
            free = np.ones(len(mean), dtype=bool)
            gram = self._all_matrix(base).copy()
            factor = scipy.linalg.cho_factor(identity + scale * gram)
            y = scipy.linalg.cho_solve(factor, target - rows @ mean)
        value, values = dual(y)
        for _ in range(_ROWS_MAX_STEPS):
            # The Newton matrix of the values F above their minimum
            changed = free != (values > lower)
            free = values > lower
            if changed.any():
                gram = self._matrix(gram, free, changed, base)
                factor = None
            if factor is None:
                factor = scipy.linalg.cho_factor(identity + scale * gram)
            # At the solution, the gradient of the dual is 0, to
            # rounding
            gradient = y + rows @ values - target
            if np.linalg.norm(gradient) <= _ROWS_GRADIENT * (
                    1 + np.linalg.norm(target)):
                break
            step = -scipy.linalg.cho_solve(factor, gradient)
            length, trial, trial_values = _backtrack(
                dual, y, step, value, float(step @ gradient))
            # The solution to rounding: a full step that keeps F, or no
            # step that lowers the dual beyond rounding, e.g. of a value
            # at its minimum, in F and out of it from step to step
            stalled = not value - trial > _ROWS_ROUNDING * abs(value)
            if not stalled:
                y, value, values = y + length * step, trial, trial_values
            if stalled or (
                    length == 1 and np.array_equal(values > lower, free)):
                break
        else:
            raise ModelEvaluationError(
                f"the values solved on rows did not converge in "
                f"{_ROWS_MAX_STEPS} Newton steps")
        if std is not None:
            self._last = y, free, gram
        return values, factor

    def _all_matrix(self, base: np.ndarray) -> np.ndarray:
        """
        Return the matrix A B A^T of all values, of the variances B
        (made once for them).
        """
        if self._all is None or not np.array_equal(self._all[1], base):
            self._all = (self._rows * base) @ self._rows.T, base
        return self._all[0]

    def _matrix(
            self,
            gram: np.ndarray,
            free: np.ndarray,
            changed: np.ndarray,
            base: np.ndarray
    ) -> np.ndarray:
        """
        Return the matrix A_F B A_F^T of the free values F, of the
        variances B: from that of the values before the changed ones
        changed, gram (updated in place), from that of all values
        without the others, or anew, whichever takes the fewest columns.
        """
        rows = self._rows
        nchanged, nfree = int(changed.sum()), int(free.sum())
        nfixed = len(free) - nfree
        if nchanged <= min(nfree, nfixed):
            sign = np.where(free[changed], 1.0, -1.0)
            gram += (
                (rows[:, changed] * (sign * base[changed]))
                @ rows[:, changed].T)
            return gram
        if nfixed <= nfree:
            fixed = ~free
            return (
                self._all_matrix(base)
                - (rows[:, fixed] * base[fixed]) @ rows[:, fixed].T)
        return (rows[:, free] * base[free]) @ rows[:, free].T


def _backtrack(
        dual: Callable[[np.ndarray], tuple[float, np.ndarray]],
        y: np.ndarray,
        step: np.ndarray,
        value: float,
        slope: float
) -> tuple[float, float, np.ndarray]:
    """
    Return how much of a Newton step from y to take: all of it, halved
    until it lowers the dual enough (from value, along slope), over the
    kinks of its max; with the dual there, and its values.
    """
    length = 1.0
    while True:
        trial, trial_values = dual(y + length * step)
        if (trial <= value + _ROWS_ARMIJO * length * slope
                or length < _ROWS_MIN_STEP):
            return length, trial, trial_values
        length /= 2


def _inverse_diagonal(factor: tuple[np.ndarray, bool]) -> np.ndarray:
    """
    Return the diagonal of the inverse of a matrix from its Cholesky
    factor (U^T U, or L L^T), by the inverse of the factor.
    """
    triangle, is_lower = factor
    trtri, = scipy.linalg.get_lapack_funcs(('trtri',), (triangle,))
    inverse, info = trtri(triangle, lower=is_lower)
    if info != 0:
        raise ModelEvaluationError(
            f"the Newton matrix of the values solved on rows is singular "
            f"(trtri: {info})")
    inverse = np.tril(inverse) if is_lower else np.triu(inverse)
    return np.sum(inverse ** 2, axis=0 if is_lower else 1)


def check_together(solves: Sequence[Solve], sizes: Sequence[int]) -> None:
    """
    Check that values of the given solves, the given number of each, can
    be solved together (see solve_together): of Gaussian priors and one
    likelihood, and 'profiled' if more than one value has a minimum
    (their integral has no exact formula).

    Parameters
    ----------
    solves : Sequence of Solve
        The solves.
    sizes : Sequence of int
        The number of values of each.

    Raises
    ------
    ValueError
        If they cannot be solved together.
    """
    priors = [_prior(solve) for solve in solves]
    likelihoods = {solve.likelihood() for solve in solves}
    if len(likelihoods) > 1:
        raise ValueError(
            f"values solved together take one likelihood; they have "
            f"{sorted(likelihoods)}")
    if sum(sizes) > 1 and likelihoods == {'integrated'} and any(
            prior.minimum is not None for prior in priors):
        raise ValueError(
            f"{sum(sizes)} values solved together above a minimum have no "
            f"exact integral for the log-likelihood: give their solves the "
            f"likelihood 'profiled' (the log-likelihood at their best "
            f"values), or no minimum")
    if len({prior.std_aicp for prior in priors}) > 1:
        raise ValueError(
            "values solved together take one standard deviation chosen by "
            "AICp: their solves have the same std_aicp, or none")


def solve_together(
        solves: Sequence[Solve],
        sizes: Sequence[int],
        normal: np.ndarray,
        rhs: np.ndarray
) -> Solution:
    """
    Return the values of the given solves solved together, the given
    number of each in their order, of the sums of their values
    (see Solve.solve_coupled), each of the Gaussian prior of its solve
    (mean mu, standard deviation s, minimum c): with
    N' = N + diag(1/s^2) and b' = b + mu/s^2, without a minimum, the
    best values solve N' x = b', the integral is
    -chi2 / 2 at them - log det(N') / 2 - sum log(s), and their
    effective number is the trace of N'^-1 N; with a minimum, the best
    values are those of the least squares of N' and b' above it (bounded
    variables), their effective number that trace over those above it,
    and they are profiled (see check_together). One value alone takes
    the formulas of SolveGauss.

    Parameters
    ----------
    solves : Sequence of Solve
        The solves.
    sizes : Sequence of int
        The number of values of each.
    normal, rhs : np.ndarray
        The normal matrix N and the right-hand side b of their sums.

    Returns
    -------
    Solution
        The values solved.

    Raises
    ------
    ValueError
        If they cannot be solved together (see check_together).
    ModelEvaluationError
        If there are several and their sums are not finite (e.g. of a
        model that failed; one value alone is then NaN).
    """
    check_together(solves, sizes)
    if len(rhs) == 1:
        return solves[0].solve(normal[0], rhs)
    _check_finite(normal, rhs)
    return _chosen_together(
        solves, lambda std: _together_with(
            solves, sizes, normal, rhs, std))


def solve_together_rows(
        solves: Sequence[Solve],
        sizes: Sequence[int],
        rows: np.ndarray,
        target: np.ndarray,
        ndata: int | None = None
) -> Solution:
    """
    Return the values of the given solves solved together, as
    solve_together, of the rows of their chi-square rather than its
    sums: of the residuals A u - t of the values u (e.g. over the errors
    of the data), N = A^T A and b = A^T t. For many values and fewer
    rows (e.g. the weights of the orbits of Schwarzschild models), as N
    is never made.

    They are solved on the dual, in one variable per row (the semismooth
    Newton method): y = t - A u, u = max(c, mu + s^2 A^T y), whose
    Newton matrix is H = I + A_F S_F^2 A_F^T over the values F above
    their minimum (the dual is quadratic where F holds, so a full step
    that keeps it reaches the solution), from the solution without the
    minimum (from the means of the priors, the minimum cuts the steps
    short, and from the solution of similar rows it takes more of them);
    at the standard deviations that AICp tries (see SolveGauss), each
    from the solution at the last one (see _RowsSolver). Then the
    effective number of the values is n - tr(H^-1), and the integral of
    the likelihood (without a minimum) -log det(H) / 2: those of
    solve_together, by the identities of Woodbury and Sylvester.

    Parameters
    ----------
    solves : sequence of Solve
        The solves.
    sizes : sequence of int
        The number of values of each, in their order.
    rows : np.ndarray
        The matrix A, of shape (n, K) for K values.
    target : np.ndarray
        The vector t, of shape (n,).
    ndata : int, optional
        The number of the rows of the data, the first ones; the others
        are of the prior (e.g. constraints): their residuals count in
        the chi-square, but not in the effective number (that of the
        rows of the data, sum of 1 - (H^-1)_ii over them). By default,
        all.

    Returns
    -------
    Solution
        The solution.

    Raises
    ------
    ValueError
        If they cannot be solved together (see check_together).
    ModelEvaluationError
        If the rows are not finite (e.g. of a model that failed), or
        the Newton steps do not reach the solution, or their matrix is
        singular.
    """
    check_together(solves, sizes)
    _check_finite(rows, target)
    return _chosen_together(
        solves, _RowsSolver(solves, sizes, rows, target, ndata).solve)


def _check_finite(*arrays: np.ndarray) -> None:
    """
    Raise ModelEvaluationError unless the arrays of values solved
    together are finite: those of a model that failed (e.g. NaN) have
    no solution, which a fitter takes as a point it cannot evaluate.
    """
    if not all(np.all(np.isfinite(array)) for array in arrays):
        raise ModelEvaluationError(
            "the solved values cannot be solved: the model is not finite")


def _together_with(
        solves: Sequence[Solve],
        sizes: Sequence[int],
        normal: np.ndarray,
        rhs: np.ndarray,
        std: float | None
) -> tuple[Solution, float]:
    """
    Return the values of solve_together at the standard deviation std
    of all priors (theirs if None), and the chi-square of the data (but
    a term without the values).
    """
    mean, std, lower = _priors(solves, sizes, std)
    precision = 1 / std ** 2
    normal_prior = normal + np.diag(precision)
    rhs_prior = rhs + mean * precision
    log_term = 0.0
    if np.all(np.isinf(lower)):
        factor = scipy.linalg.cho_factor(normal_prior)
        values = scipy.linalg.cho_solve(factor, rhs_prior)
        free = np.ones(len(rhs), dtype=bool)
        if solves[0].likelihood() == 'integrated':
            log_term = (
                -float(np.sum(np.log(np.diag(factor[0]))))
                - float(np.sum(np.log(std))))
    else:
        # The least squares of R x = t, R^T R = N' and R^T t = b',
        # whose chi-square is that of the values but a constant
        upper = scipy.linalg.cholesky(normal_prior)
        target = scipy.linalg.solve_triangular(upper, rhs_prior, trans='T')
        values = scipy.optimize.lsq_linear(
            upper, target, bounds=(lower, np.inf), method='bvls').x
        free = values > lower
    # The effective number of the values: the trace of N'^-1 N over
    # those above their minimum, which their data set
    normal_free = normal[np.ix_(free, free)]
    m_eff = 0.0
    if free.any():
        m_eff = float(np.trace(np.linalg.solve(
            normal_free + np.diag(precision[free]), normal_free)))
    chi2 = float(values @ normal @ values - 2 * rhs @ values)
    return Solution(
        values, (values - mean) / std, log_term, m_eff), chi2


def _chosen_together(
        solves: Sequence[Solve],
        solve_with: Callable[[float | None], tuple[Solution, float]]
) -> Solution:
    """
    Return the solution of values solved together, of the function of
    their solution at a standard deviation of their priors (and the
    chi-square of their data): at theirs, or chosen by AICp in their
    range (see SolveGauss).
    """
    span = _prior(solves[0]).std_aicp
    if span is None:
        return solve_with(None)[0]
    return _chosen(solve_with, span)


def _chosen(
        solve_with: Callable[[float], tuple[Solution, float]],
        span: tuple[float, float]
) -> Solution:
    """
    Return the solution of the standard deviation of a prior in a range
    of the least AICp = chi2 + 2 m_eff of the data (see SolveGauss), of
    the function of the solution at a standard deviation and the
    chi-square of the data: by a bounded minimisation in its ln.
    """
    best: list[tuple[float, Solution]] = []

    def aicp(ln_std: float) -> float:
        solution, chi2 = solve_with(math.exp(ln_std))
        value = chi2 + 2 * solution.m_eff
        if not best or value < best[0][0]:
            best[:] = [(value, solution)]
        return value
    scipy.optimize.minimize_scalar(
        aicp, bounds=np.log(span), method='bounded',
        options=dict(xatol=_AICP_TOLERANCE))
    return best[0][1]


def _priors(
        solves: Sequence[Solve],
        sizes: Sequence[int],
        std: float | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Return the mean, the standard deviation (that given, if any) and the
    minimum (-inf without one) of the Gaussian prior of each value of
    the given solves, the given number of each, in their order.
    """
    priors = [_prior(solve) for solve in solves]
    mean = np.repeat([prior.mean for prior in priors], sizes)
    std = (
        np.repeat([prior.std for prior in priors], sizes) if std is None
        else np.full(len(mean), std))
    lower = np.repeat([
        -np.inf if prior.minimum is None else prior.minimum
        for prior in priors], sizes)
    return mean, std, lower


def _prior(solve: Solve) -> GaussianPrior:
    """
    Return the Gaussian prior of the values of a solve.

    Raises
    ------
    ValueError
        If they have none: only values of Gaussian priors are solved
        together (see check_together).
    """
    if (prior := solve.gaussian_prior()) is None:
        raise ValueError(
            "values solved together take Gaussian priors (solves of type "
            "'gauss')")
    return prior


solve_parser = TypedParser(Solve, [SolveGauss], family='solve',
    family_title='Solve')
