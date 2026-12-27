"""
The objective: the comparison of the models of the observations of a
group with their data (see Objective), and its evaluations and merits.
"""

import dataclasses
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, NamedTuple, Self

import numpy as np

from gbkfit.dataset import Dataset
from gbkfit.model import Extras
from gbkfit.observation import (
    GroupPlan, HostModelData, ModelData, ObservationGroup, models_to_host)
from gbkfit.params import ParamDesc, ParamValues, Solution, Solve
from ._blocks import Block, make_blocks
from ._comparisons import Comparison, comparison_of
from ._solvable import solved_elements
from .likelihoods import Likelihoods, _observation_named


__all__ = [
    'FitStatistics',
    'Merits',
    'Objective',
    'ObjectiveEvaluation'
]


class Merits(NamedTuple):
    """
    The numbers of an evaluation of an objective by which fitters judge
    the models (see Objective.merits).

    Attributes
    ----------
    chi2 : float
        The chi-square (see Objective.chi2).
    log_likelihood : float
        The log-likelihood (see Objective.log_likelihood).
    aicp : float
        The AICp (see Objective.aicp).
    """
    chi2: float
    log_likelihood: float
    aicp: float


@dataclasses.dataclass(frozen=True)
class ObjectiveEvaluation:
    """
    An evaluation of an objective at the values of its parameters
    (see Objective.evaluate): its merits, the parts of its chi-square,
    and the values of its solved elements there.

    Attributes
    ----------
    merits : Merits
        The numbers by which fitters judge the models.
    data_chi2 : float
        The chi-square of the comparisons of the data with the models,
        with the noise residuals of a fitted noise (see noise_chi2).
    noise_chi2 : float
        The sum of the squared noise residuals (see LikelihoodGauss):
        the part of data_chi2 that is not of the data (0 without a
        fitted noise).
    censored_chi2 : float
        The part of data_chi2 of censored values
        (see Comparison.censored_chi2).
    prior_chi2 : float
        The sum of the squared residuals of the priors of the solved
        values (and of the constraints of the light of orbits): the rest
        of the chi-square, not of the data.
    nnuisance : float
        The effective number of the solved values (the sum of their
        m_eff; see Solve): how much the data decide them.
    profiled_prior_chi2 : float
        The part of prior_chi2 of the values solved 'profiled'
        (see Solve.likelihood).
    profiled_nnuisance : float
        The part of nnuisance of the values solved 'profiled'.
    solved : dict
        The values of the solved elements, by element name
        (see ParamSpace.evaluate).
    """
    merits: Merits
    data_chi2: float
    noise_chi2: float
    censored_chi2: float
    prior_chi2: float
    nnuisance: float
    profiled_prior_chi2: float
    profiled_nnuisance: float
    solved: dict[str, float]


@dataclasses.dataclass(frozen=True)
class FitStatistics:
    """
    The statistics of a fit at an evaluation of an objective
    (see Objective.statistics): of its free elements, fitted, and its
    solved values, which count by how much the data decide them.

    Attributes
    ----------
    nfitted : float
        The number of fitted quantities: the free elements and the
        effective number of the solved values
        (see ObjectiveEvaluation.nnuisance).
    dof : float
        The degrees of freedom: the number of independent residuals
        (see Objective.nindependent; fewer than the residuals for
        correlated noise), less those of censored values
        (see Objective.ncensored) and nfitted.
    reduced_chi2 : float
        The chi-square of the data alone (without the residuals of the
        priors of solved values, the noise residuals of a fitted noise
        and the residuals of censored values) over dof; NaN if
        dof <= 0.
    aic : float
        The Akaike information criterion, -2 ln L + 2 k, of a likelihood
        L and a number k of fitted quantities: the lower, the better a
        model, of several fitted to the same data. k counts the free
        elements. Values solved 'integrated' (see Solve.likelihood) are
        integrated out of L under their prior (the log-likelihood), and
        not counted in k: the marginal AIC. Values solved 'profiled'
        count in k by their effective number (see nfitted), and L leaves
        out the residuals of their prior: the conditional AIC (Vaida &
        Blanchard 2005; Hastie & Tibshirani 1990, sec. 6.8).
    bic : float
        The Bayesian information criterion, -2 ln L + k ln n, of the L
        and k of aic and the number n of independent residuals
        (see Objective.nindependent).
    aicp : float
        The AICp (Lipka & Thomas 2021): the chi-square of the data
        (see Objective.aicp) plus twice the number of fitted quantities
        (see nfitted): the lower, the better a model, of several fitted
        to the same data, whose solved values are regularised by their
        priors (e.g. Schwarzschild models). Without solved values, it is
        the chi-square plus twice the number of the free elements.
    """
    nfitted: float
    dof: float
    reduced_chi2: float
    aic: float
    bic: float
    aicp: float


class Objective:
    """
    The comparison of the models of the observations of a group with
    their data, each under its likelihood (see Likelihoods), on the
    drivers of a plan of the group (see ObservationGroup.plan).

    It compares the observations with data (see observations): each has
    a comparison of its kind of likelihood (see Comparison and
    comparison_of), its residuals, of each value of its data, and the
    terms of the chi-square beyond them (e.g. the noise residuals of a
    fitted noise; see LikelihoodGauss). The objective sums them. It
    evaluates the models of those observations only: those of the others
    (e.g. a prediction of a band without data, at the values a fit
    finds) are evaluated by who wants them (see GroupPlan.model_h).

    The elements of parameters can be solved at each evaluation, rather
    than fitted (see Solve and ParamSpace): those that the models are
    linear in, in blocks solved together by the form in which they are
    (see solvable for the forms, and check_solves for the rules). Sums
    of parts (e.g. amplitudes of the light of components) are solved
    together where their parts of the model fall on the same data; the
    weights of the orbits of the stars of a spheroid are solved in the
    series of the data that measure them, which it compares in place of
    the models of their plans (see model_h); a flux scale of an
    observation is solved alone. The values are solved from the
    observations with data alone. The priors of the solved values add
    residuals after those of the data; the log-likelihood has the values
    integrated out, or at their best values (see Solve). They are
    nuisance parameters (see ObjectiveEvaluation.nnuisance); an
    evaluation gives their values (see evaluate).

    Its memory on the devices (and the host) is allocated on the first
    evaluation, and released by close, or when Python collects it. An
    objective is a context manager that closes on exit: fitters can keep
    it alive after a fit (e.g. lmfit, in reference cycles), with its
    memory, until Python collects it. A copy of it (e.g. pickled for
    another process) is an objective of a copy of its plan
    (see GroupPlan), with memory of its own. Threads can share one
    objective: each evaluation holds the lock of its plan
    (see GroupPlan.lock) until it has read its memory; the methods of
    the last evaluation (e.g. observation_reduced_chi2) are of the one
    that ran last.

    The methods for fitters return totals over all observations and new
    arrays (chi2, log_likelihood, aicp, merits, residuals). The others
    return a value or new arrays of each observation it compares
    (see observations): what it returns on the host is the caller's (its
    methods end in _h); its memory on the devices, which the next
    evaluation overwrites, it keeps to itself.

    Parameters
    ----------
    group_plan : GroupPlan
        The plan of the observations.
    likelihoods : Likelihoods
        The likelihoods of the observations, of the group of the plan,
        with the data of each (see Likelihoods), of which at least one
        observation has data.
    solves : Mapping, optional
        The solve of each solved element of the parameters, by element
        name (see ParamSpace.solves); none by default.

    Raises
    ------
    ValueError
        If no observation has data, the likelihoods are of another
        group, the solves have problems (all of them, see check_solves),
        or the comparison of an observation cannot be made
        (see Comparison).
    """

    def __init__(
            self,
            group_plan: GroupPlan,
            likelihoods: Likelihoods,
            solves: Mapping[str, Solve] | None = None
    ):
        group = group_plan.group()
        if likelihoods.group() is not group:
            raise ValueError(
                "the likelihoods are of another group than that of the plan "
                "(see Likelihoods.with_datasets)")
        if not likelihoods.observations():
            raise ValueError(
                "an objective compares observations with their data, and no "
                "observation has data")
        self._solves = dict(solves or {})
        solved = solved_elements(group, likelihoods, self._solves)
        observations = group.observations()
        drivers = group_plan.observation_drivers()
        self._group_plan = group_plan
        self._group = group
        self._likelihoods = likelihoods
        # The observations it compares, by index, their data, and the
        # comparison of each, by index
        self._observed = likelihoods.observations()
        datasets = likelihoods.datasets()
        self._datasets = tuple(datasets[i] for i in self._observed)
        self._comparisons = {
            i: comparison_of(
                observations[i], datasets[i], likelihood, drivers[i])
            for i, likelihood in likelihoods.items()}
        # The blocks solved before the models, and the flux scales,
        # solved after them (see make_blocks)
        self._basis_blocks, self._scales = make_blocks(
            group_plan, self._comparisons, solved)
        # Every block, in the order of their values (see evaluate)
        self._blocks: tuple[Block, ...] = (
            *self._scales.blocks(), *self._basis_blocks)
        # The residuals that count of each comparison
        # (see _counted_indices)
        self._counted: list[np.ndarray] | None = None
        self._reset_memory()

    def _reset_memory(self) -> None:
        """
        Drop its memory (see prepare and close): the next evaluation
        allocates it again.
        """
        for c in self._comparisons.values():
            c.close()
        for block in self._blocks:
            block.close()
        self._scales.close()
        # The solution of each block of the last evaluation, and whether
        # its memory holds one (see _check_evaluated)
        self._solutions: dict[Block, Solution] = {}
        self._evaluated = False
        # The memory is allocated on the first evaluation (see prepare)
        self._prepared = False

    def __reduce__(self) -> tuple[type, tuple]:
        # Copies make their memory again
        return Objective, (self._group_plan, self._likelihoods, self._solves)

    def observations(self) -> tuple[int, ...]:
        """
        Return the observations it compares, those with data, by their
        index in the group: those of the arrays of each observation that
        its methods return.
        """
        return self._observed

    def datasets(self) -> tuple[Dataset, ...]:
        """Return the data of each observation it compares."""
        return self._datasets

    def likelihoods(self) -> Likelihoods:
        """Return the likelihoods of the observations."""
        return self._likelihoods

    def group(self) -> ObservationGroup:
        """Return the observations."""
        return self._group

    def group_plan(self) -> GroupPlan:
        """Return the plan of the observations."""
        return self._group_plan

    def with_datasets(self, datasets: Sequence[Dataset]) -> Objective:
        """
        Return a copy of it with other data of the observations it
        compares (e.g. those of a bootstrap): one dataset for each, in
        the order of observations, for which its observations are made
        (see Observation.for_data). Its plan shares what it can with its
        own (see GroupPlan.for_datasets), and its comparisons share what
        they can with its own (see Comparison.share): e.g. the refits of
        a bootstrap work out the whitening of correlated noise once.

        Parameters
        ----------
        datasets : Sequence of Dataset
            The data of each observation it compares.

        Returns
        -------
        Objective
            The copy.

        Raises
        ------
        ValueError
            If there is not one dataset for each observation it
            compares, or a dataset does not suit its observation or its
            likelihood.
        """
        if len(datasets) != len(self._observed):
            raise ValueError(
                f"the copy takes one dataset for each observation the "
                f"objective compares ({len(self._observed)}); there are "
                f"{len(datasets)}")
        new = dict(zip(self._observed, datasets))
        plan = self._group_plan.for_datasets(new)
        likelihoods = self._likelihoods.with_datasets(plan.group(), [
            new.get(i, dataset)
            for i, dataset in enumerate(self._likelihoods.datasets())])
        objective = Objective(plan, likelihoods, self._solves)
        objective.share(self)
        return objective

    def share(self, other: Objective) -> None:
        """
        Take what its comparisons can share with those of an objective
        of the same observations and likelihoods with other data, before
        its first evaluation (see Comparison.share).

        Parameters
        ----------
        other : Objective
            The other objective.
        """
        for i, comparison in self._comparisons.items():
            if i in other._comparisons:
                comparison.share(other._comparisons[i])

    def close(self) -> None:
        """
        Release its memory on the devices and the host now, rather than
        when Python collects it (e.g. hundreds of megabytes of the
        whitening of correlated noise, see LikelihoodGauss, or of the
        samples of orbits), with that of its plan
        (see GroupPlan.close). The next evaluation allocates it again.
        """
        self._reset_memory()
        self._group_plan.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def pdescs(self) -> dict[str, ParamDesc]:
        """
        Return the parameters of the models and of the likelihoods, by
        name (prefixed; see Likelihoods.pdescs).
        """
        return self._group.pdescs() | self._likelihoods.pdescs()

    def constants(self) -> dict[str, Any]:
        """Return the constants of the models, by name (prefixed)."""
        return self._group.constants()

    def prepare(self) -> None:
        """
        Allocate its memory, and prepare the comparisons
        (see Comparison.prepare; e.g. they work out the whitening of
        correlated noise). The first evaluation calls it; it does
        nothing once done (until close).
        """
        if self._prepared:
            return
        for c in self._comparisons.values():
            c.prepare()
        self._scales.prepare()
        self._prepared = True

    def chi2(
            self,
            params: ParamValues,
            out_extra: Extras | None = None
    ) -> float:
        """
        Return the chi-square of all observations: the sum of their
        squared weighted residuals (with those of the priors of solved
        values and the noise residuals, if any; see residuals), or -2
        times the log-likelihood of a likelihood without residuals
        (see LikelihoodUser).

        Parameters
        ----------
        params, out_extra
            See evaluate.

        Returns
        -------
        float
            The chi-square.
        """
        return self.merits(params, out_extra).chi2

    def log_likelihood(
            self,
            params: ParamValues,
            out_extra: Extras | None = None
    ) -> float:
        """
        Return the log-likelihood of all observations: -chi2 / 2 (but
        the constant of scale_min that the noise residuals of a fitted
        noise hold; see LikelihoodGauss), and with solved values, their
        integral (see Solve). The part of the Gaussian normalisation
        that depends only on the errors of the data is left out (with a
        fitted noise, the rest is in the chi-square, as its noise
        residuals).

        Parameters
        ----------
        params, out_extra
            See evaluate.

        Returns
        -------
        float
            The log-likelihood.
        """
        return self.merits(params, out_extra).log_likelihood

    def aicp(
            self,
            params: ParamValues,
            out_extra: Extras | None = None
    ) -> float:
        """
        Return the AICp of all observations (Lipka & Thomas 2021): the
        chi-square of the data plus twice the effective number of the
        solved values (see ObjectiveEvaluation.nnuisance), without the
        residuals of their priors, which are not of the data (with the
        noise residuals of a fitted noise, which are). Of models whose
        solved values are regularised by their priors (e.g. the weights
        of orbits), the lower, the better: the chi-square alone prefers
        the weakest regularisation, which fits the noise. Without solved
        values, it is the chi-square, but the constant of a fitted noise
        (as log_likelihood).

        Parameters
        ----------
        params, out_extra
            See evaluate.

        Returns
        -------
        float
            The AICp.

        References
        ----------
        Lipka, M., & Thomas, J. 2021, MNRAS, 504, 4599
        """
        return self.merits(params, out_extra).aicp

    def merits(
            self,
            params: ParamValues,
            out_extra: Extras | None = None
    ) -> Merits:
        """
        Return the chi-square, the log-likelihood and the AICp of all
        observations, of one evaluation (see evaluate).

        Parameters
        ----------
        params, out_extra
            See evaluate.

        Returns
        -------
        Merits
            The merits.
        """
        return self.evaluate(params, out_extra).merits

    def evaluate(
            self,
            params: ParamValues,
            out_extra: Extras | None = None
    ) -> ObjectiveEvaluation:
        """
        Evaluate the models and compare them with the data: return the
        merits (see chi2, log_likelihood and aicp), the parts of the
        chi-square and the solved values there.

        Parameters
        ----------
        params : ParamValues
            The parameters of the models, prefixed (see pdescs).
        out_extra : Extras, optional
            Where the extra outputs of the models go, if wanted.

        Returns
        -------
        ObjectiveEvaluation
            The evaluation.

        Raises
        ------
        ModelEvaluationError
            If the models cannot be evaluated at the values (fitters
            count such values as ones they cannot evaluate).
        """
        with self._group_plan.lock():
            self._update_residual_d(params, out_extra)
            return self._evaluation()

    def _evaluation(self) -> ObjectiveEvaluation:
        """
        Return the evaluation of the residuals last evaluated
        (see evaluate).
        """
        comparisons = self._comparisons.values()
        with self._group_plan.timers().measure('objective_residual_sum_eval'):
            data_chi2 = float(sum(
                c.chi2() for c in comparisons))
        prior_chi2 = float(sum(
            np.sum(residuals ** 2) for residuals in self._solve_residuals()))
        chi2 = data_chi2 + prior_chi2
        # The noise residuals of fitted scales hold a constant of their
        # scale_min, which the log-likelihood and the AICp leave out
        constant = float(sum(c.noise_constant() for c in comparisons))
        log_likelihood = -0.5 * (chi2 + constant) + float(sum(
            solution.log_term for solution in self._solutions.values()))
        nnuisance = self._nnuisance()
        profiled = [
            self._solutions[block] for block in self._blocks
            if block.likelihood() == 'profiled']
        return ObjectiveEvaluation(
            Merits(chi2, log_likelihood,
                   data_chi2 + constant + 2 * nnuisance),
            data_chi2=data_chi2, noise_chi2=self._noise_chi2(),
            censored_chi2=float(sum(c.censored_chi2() for c in comparisons)),
            prior_chi2=prior_chi2, nnuisance=nnuisance,
            profiled_prior_chi2=float(sum(
                np.sum(solution.residuals ** 2) for solution in profiled)),
            profiled_nnuisance=float(sum(
                solution.m_eff for solution in profiled)),
            solved=self._solved_values())

    def residuals(
            self,
            params: ParamValues,
            out_extra: Extras | None = None,
            counted_only: bool = False
    ) -> np.ndarray:
        """
        Return the weighted residuals of all observations, one after the
        other, in a new array (in float64; see residual_vector_h for
        each observation), after them the residuals of the priors of the
        solved values (see Solve), and then the noise residuals of each
        observation (see LikelihoodGauss), if any. Those of an
        observation are one for each value of its data items, 0 where a
        value does not count (see Comparison.counted), or only those
        that count.

        Parameters
        ----------
        params, out_extra
            See evaluate.
        counted_only : bool, optional
            Whether to leave out the residuals that do not count, always
            0: what a solver needs (those of a masked cube are mostly of
            values that do not count, which would make the Jacobian of a
            least-squares solver many times larger, and slower).

        Returns
        -------
        np.ndarray
            The residuals (a new array on every call: solvers that keep
            the residuals of earlier calls, e.g. scipy's least_squares,
            need one).

        Raises
        ------
        ValueError
            If an observation gives no residuals
            (see require_residuals).
        ModelEvaluationError
            If the models cannot be evaluated at the values
            (see evaluate).
        """
        self.require_residuals()
        with self._group_plan.lock():
            self._update_residual_h(params, out_extra)
            comparisons = self._comparisons.values()
            # Joined from the memory of the comparisons into a new array
            vectors = [c.residual_vector_h() for c in comparisons]
            if counted_only:
                vectors = [
                    vector[counted] for vector, counted
                    in zip(vectors, self._counted_indices())]
            noise = [c.noise_residuals() for c in comparisons]
            return np.concatenate(
                [*vectors, *self._solve_residuals(), *noise],
                dtype=np.float64)

    def _counted_indices(self) -> list[np.ndarray]:
        """
        Return the indices of the residuals that count of each
        observation (see Comparison.counted), worked out once: they
        depend on its data and likelihood alone.
        """
        if self._counted is None:
            self._counted = [
                np.flatnonzero(c.counted())
                for c in self._comparisons.values()]
        return self._counted

    def residuals_and_merits(
            self,
            params: ParamValues,
            out_extra: Extras | None = None,
            counted_only: bool = False
    ) -> tuple[np.ndarray, Merits]:
        """
        Return the weighted residuals (see residuals) and the merits
        (see merits) of one evaluation of the models.

        Parameters
        ----------
        params, out_extra, counted_only
            See residuals.

        Returns
        -------
        np.ndarray
            The residuals (a new array).
        Merits
            The merits.
        """
        with self._group_plan.lock():
            residuals = self.residuals(params, out_extra, counted_only)
            return residuals, self._evaluation().merits

    def pointwise_log_likelihood(self, params: ParamValues) -> np.ndarray:
        """
        Return the log-likelihood of each data point of all observations
        that counts (see Comparison.counted; not the values the data
        mask), in the order of residuals: -r^2 / 2 of its weighted
        residual r, so that they sum to the log-likelihood
        (see log_likelihood); for criteria of models that leave points
        out (e.g. PSIS-LOO; Vehtari et al. 2017). With correlated noise,
        the points are the components of the whitening, not the pixels.

        Parameters
        ----------
        params : ParamValues
            The parameters of the models, prefixed (see pdescs).

        Returns
        -------
        np.ndarray
            The log-likelihood of each point.

        Raises
        ------
        ValueError
            If values are solved (see Solve), whose terms are not of
            single points, or an observation gives no residuals
            (see require_residuals).
        NotImplementedError
            If an observation fits its noise.
        ModelEvaluationError
            If the models cannot be evaluated at the values
            (see evaluate).

        References
        ----------
        Vehtari, A., Gelman, A., & Gabry, J. 2017, Stat. Comput., 27,
            1413
        """
        if self._blocks:
            raise ValueError(
                "the log-likelihood with solved values (e.g. flux scales) "
                "is not a sum over single points")
        if any(c.noise_residuals().size for c in self._comparisons.values()):
            raise NotImplementedError(
                "the log-likelihood of each point with a fitted noise is not "
                "implemented")
        return -0.5 * self.residuals(params, counted_only=True) ** 2

    def _noise_chi2(self) -> float:
        """
        Return the sum of the squared noise residuals of all
        observations (see LikelihoodGauss), of the last evaluation.
        """
        return float(sum(c.noise_chi2() for c in self._comparisons.values()))

    def solves(self) -> dict[str, Solve]:
        """Return the solve of each solved element, by element name."""
        return dict(self._solves)

    def _solved_values(self) -> dict[str, float]:
        """
        Return the values of the solved elements of the last evaluation,
        by element name (see ParamSpace.evaluate).
        """
        values = {}
        for block in self._blocks:
            values.update(zip(
                block.elements(), self._solutions[block].values.tolist()))
        return values

    def _nnuisance(self) -> float:
        """
        Return the effective number of the solved values of the last
        evaluation (see ObjectiveEvaluation.nnuisance).
        """
        # Each solved value counts by how much its data decide it (its
        # m_eff: 1 decided by the data, 0 by its prior or at its
        # minimum), not as 1: a value its data decide uses up a degree
        # of freedom, and the residual of its prior, about 0 then, is
        # not a residual of the data (see nresiduals)
        return float(sum(
            solution.m_eff for solution in self._solutions.values()))

    def nresiduals(self) -> int:
        """
        Return the number of residuals of the data that count: those of
        the comparisons (see Comparison.nresiduals); not the residuals
        of the priors of solved values
        (see ObjectiveEvaluation.nnuisance), nor the noise residuals
        (see LikelihoodGauss), which are not of the data.
        """
        return sum(c.nresiduals() for c in self._comparisons.values())

    def observation_nresiduals(self) -> tuple[int, ...]:
        """
        Return the number of residuals that count of each observation
        that it compares (see nresiduals), in the order of datasets and
        of the residuals.
        """
        return tuple(c.nresiduals() for c in self._comparisons.values())

    def nindependent(self) -> float:
        """
        Return the number of independent residuals that the residuals
        are worth (see nresiduals): the chi-square that the noise of the
        data gives them on average, one for each that counts, but those
        of the data items whose noise is correlated, which are worth
        fewer (see Whitening). The degrees of freedom of a fit are of
        them. It works out the whitening of the residuals, if not yet
        (see prepare).
        """
        self.prepare()
        return sum(c.nindependent() for c in self._comparisons.values())

    def ncensored(self) -> int:
        """
        Return the number of the residuals of censored values
        (see Comparison.censored_chi2), among nresiduals.
        """
        return sum(c.ncensored() for c in self._comparisons.values())

    def censored_chi2(self) -> float:
        """
        Return the part of the chi-square of the data of the last
        evaluation of censored values (see Comparison.censored_chi2).

        Raises
        ------
        RuntimeError
            If it has no evaluation (see evaluate).
        """
        self._check_evaluated()
        return float(sum(
            c.censored_chi2() for c in self._comparisons.values()))

    def statistics(
            self, evaluation: ObjectiveEvaluation, nfree: int
    ) -> FitStatistics:
        """
        Return the statistics of a fit at an evaluation of it, of nfree
        free elements (see FitStatistics).
        """
        merits = evaluation.merits
        nfitted = nfree + evaluation.nnuisance
        dof = self.nindependent() - self.ncensored() - nfitted
        data_chi2 = (
            evaluation.data_chi2 - evaluation.noise_chi2
            - evaluation.censored_chi2)
        # The information criteria: of values solved 'integrated', the
        # marginal (the log-likelihood holds their Occam factor, so they
        # do not count again); of values solved 'profiled', the
        # conditional (they count by their m_eff, and the residuals of
        # their prior, a penalty, are not of the likelihood)
        deviance = (
            -2 * merits.log_likelihood - evaluation.profiled_prior_chi2)
        ncounted = nfree + evaluation.profiled_nnuisance
        return FitStatistics(
            nfitted=nfitted, dof=dof,
            reduced_chi2=data_chi2 / dof if dof > 0 else np.nan,
            aic=deviance + 2 * ncounted,
            bic=deviance + ncounted * float(np.log(self.nindependent())),
            aicp=merits.aicp + 2 * nfree)

    def observation_reduced_chi2(self) -> dict[int, float]:
        """
        Return the reduced chi-square of the data of each observation
        that it compares, of the last evaluation, by its index in the
        group (see observations): the chi-square of its data (as
        FitStatistics.reduced_chi2) over its independent residuals but
        those of censored values (no fitted values count against one
        observation: they are shared by all); NaN without any.

        Returns
        -------
        dict of int to float
            The reduced chi-square of each observation.

        Raises
        ------
        RuntimeError
            If it has no evaluation.
        """
        self._check_evaluated()
        result = {}
        for i, c in self._comparisons.items():
            count = c.nindependent() - c.ncensored()
            result[i] = self._data_chi2([c]) / count if count > 0 else np.nan
        return result

    def _check_evaluated(self) -> None:
        """
        Raise RuntimeError unless its memory holds an evaluation, which
        the methods of the last evaluation read (e.g. not before the
        first, after close, or after one that failed).
        """
        if not self._evaluated:
            raise RuntimeError(
                "the objective has no evaluation: evaluate it first")

    @staticmethod
    def _data_chi2(comparisons: Iterable[Comparison]) -> float:
        """
        Return the chi-square of the data of comparisons, of the last
        evaluation: without the noise residuals of a fitted noise, nor
        the residuals of censored values, nor those of the priors of
        solved values, which are not of the data.
        """
        # Of the data alone, as the degrees of freedom: the residuals
        # of the priors of solved values and the noise residuals of a
        # fitted noise are not of the data, and those of censored
        # values, about 0 well below their limits, have no degree of
        # freedom (see FitStatistics.dof)
        return float(sum(
            c.chi2() - c.noise_chi2() - c.censored_chi2()
            for c in comparisons))

    def _solve_residuals(self) -> list[np.ndarray]:
        """
        Return the residuals of the priors of the solved values of the
        last evaluation, of each solve.
        """
        return [self._solutions[block].residuals for block in self._blocks]

    def gives_residuals(self) -> bool:
        """
        Check whether the comparisons of all its observations give
        residuals (see Comparison.gives_residuals), which least squares
        and covariances need.
        """
        return all(c.gives_residuals() for c in self._comparisons.values())

    def require_residuals(self) -> None:
        """
        Raise ValueError if the comparison of an observation gives no
        residuals (e.g. a user likelihood of the log-likelihood;
        see LikelihoodUser), which least squares need.

        Raises
        ------
        ValueError
            If an observation gives no residuals.
        """
        observations = self._group.observations()
        for i, c in self._comparisons.items():
            if not c.gives_residuals():
                which = _observation_named(observations[i].name(), i)
                raise ValueError(
                    f"the likelihood of {which} is a function of the "
                    f"log-likelihood, which has no residuals (e.g. for "
                    f"least squares); give the residuals instead "
                    f"(form 'residuals'), or use another fitter")

    def residual_vector_h(
            self,
            params: ParamValues,
            out_extra: Extras | None = None
    ) -> list[np.ndarray]:
        """
        Return the residuals of each observation it compares
        (see observations), on the host: its data items one after the
        other, in a new array (without its noise residuals;
        see residuals). They are the residuals of its comparison, whose
        squares sum to its chi-square (see Comparison): weighted, and
        whitened where the noise is correlated; 0 of a likelihood
        without residuals (see gives_residuals).

        Parameters
        ----------
        params, out_extra
            See evaluate.

        Returns
        -------
        list of np.ndarray
            The residuals of each observation.

        Raises
        ------
        ModelEvaluationError
            If the models cannot be evaluated at the values
            (see evaluate).
        """
        with self._group_plan.lock():
            self._update_residual_h(params, out_extra)
            return [
                c.residual_vector_h().copy()
                for c in self._comparisons.values()]

    def residual_nddata_h(
            self,
            params: ParamValues,
            out_extra: Extras | None = None
    ) -> list[dict[str, np.ndarray]]:
        """
        Return the residuals of each data item of each observation it
        compares, on the host, as new arrays of the shape of the data
        (see residual_vector_h).

        Parameters
        ----------
        params, out_extra
            See evaluate.

        Returns
        -------
        list of dict of str to np.ndarray
            The residuals of each data item, by name, of each
            observation.

        Raises
        ------
        ModelEvaluationError
            If the models cannot be evaluated at the values
            (see evaluate).
        """
        with self._group_plan.lock():
            self._update_residual_h(params, out_extra)
            return [
                {key: residual.copy()
                 for key, residual in c.residual_nddata_h().items()}
                for c in self._comparisons.values()]

    def _update_residual_h(
            self,
            params: ParamValues,
            out_extra: Extras | None = None
    ) -> None:
        """
        Evaluate the residuals, and copy them to the host. The caller
        holds the lock of the plan.
        """
        self._update_residual_d(params, out_extra)
        with self._group_plan.timers().measure('objective_residual_d2h'):
            for c in self._comparisons.values():
                c.copy_to_host()

    def _update_residual_d(
            self,
            params: ParamValues,
            out_extra: Extras | None = None
    ) -> None:
        """
        Evaluate the models, the solved values and the residuals, under
        the lock of the plan of the models (see GroupPlan.lock): the
        blocks solved before the models (see BasisBlock), each at the
        values of those before it, the models at their values (with
        solved scales at 1, see _models_d), and the scales from those
        models (see FluxScales).
        """
        self.prepare()
        group_plan = self._group_plan
        solutions: dict[Block, Solution] = {}
        with group_plan.lock():
            # Its memory holds no evaluation until this one ends
            self._evaluated = False
            values = self._scales.neutral(params)
            for block in self._basis_blocks:
                solutions[block] = solution = block.solve(values)
                values = block.solved(values, solution)
            models = self._models_d(values, out_extra, self._observed)
            with group_plan.timers().measure('objective_residual_eval'):
                scaled, scales = self._scales.solve(models, values)
                solutions |= scaled
                for i, c in self._comparisons.items():
                    c.evaluate(models[i], values, scales.get(i, {}))
            self._solutions = solutions
            self._evaluated = True

    def model_h(
            self,
            params: ParamValues,
            out_extra: Extras | None = None
    ) -> list[HostModelData]:
        """
        Evaluate the model data of every observation of the group as it
        compares them with their data, on the host, in new arrays: those
        of solved values that it gives (e.g. the orbits in the series of
        their data), and the others as the plan evaluates them
        (see GroupPlan.model_h). The values of the parameters must have
        those of the solved elements (see evaluate and
        ObjectiveEvaluation.solved), which the models take.

        Parameters
        ----------
        params : ParamValues
            The parameters of the models, prefixed (see pdescs), with
            the values of the solved elements.
        out_extra : Extras, optional
            Where the extra outputs of the models go, if wanted
            (see GroupPlan.model_d).

        Returns
        -------
        list of HostModelData
            The model data of each observation.

        Raises
        ------
        ModelEvaluationError
            If the models cannot be evaluated at the values
            (see evaluate).
        """
        group_plan = self._group_plan
        with group_plan.lock():
            models = self._models_d(
                params, out_extra, range(self._group.nobservations()))
            return models_to_host(models, group_plan.observation_drivers())

    def _models_d(
            self,
            values: ParamValues,
            out_extra: Extras | None,
            observations: Iterable[int]
    ) -> list[ModelData]:
        """
        Return the model data of the observations of the given indices
        as it compares them, on their drivers, at the values of the
        parameters with those of the solved elements (by index; the
        others as they were): those that its blocks give
        (see BasisBlock.models), and the others evaluated by the plan
        (see GroupPlan.model_d), which evaluates the given ones too for
        their extra outputs, if wanted. The caller holds the lock of the
        plan.
        """
        given: dict[int, ModelData] = {}
        for block in self._basis_blocks:
            given |= block.models(values)
        observations = list(observations)
        evaluated = (
            observations if out_extra is not None
            else [i for i in observations if i not in given])
        models = list(self._group_plan.model_d(values, out_extra, evaluated))
        for i, model in given.items():
            models[i] = model
        return models
