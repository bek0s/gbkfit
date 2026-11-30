"""
The objective: the comparison of the models of the observations of a
group with their data (see Objective), and its evaluations and merits.
"""

import dataclasses
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, NamedTuple, Self

import numpy as np

from gbkfit.dataset import Dataset
from gbkfit.driver import DeviceArray
from gbkfit.model import Extras
from gbkfit.observation import (
    GroupPlan, HostModelData, ModelData, ModelItem, ObservationGroup)
from gbkfit.params import ParamDesc, ParamValues, Solution, Solve
from ._block import Block
from ._blocks import make_blocks
from ._comparisons import Comparison, comparison_of
from .likelihoods import Likelihoods


__all__ = [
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
    An evaluation of an objective at the values of its parameters (see
    Objective.evaluate): its merits, the parts of its chi-square, and the
    values of its solved elements there.

    Attributes
    ----------
    merits : Merits
        The numbers by which fitters judge the models.
    data_chi2 : float
        The chi-square of the comparisons of the data with the models, with
        the noise residuals of a fitted noise (see noise_chi2).
    noise_chi2 : float
        The sum of the squared noise residuals (see LikelihoodGauss):
        the part of data_chi2 that is not of the data (0 without a fitted
        noise).
    prior_chi2 : float
        The sum of the squared residuals of the priors of the solved
        values (and of the constraints of the light of orbits): the rest
        of the chi-square, not of the data.
    nnuisance : float
        The effective number of the solved values (the sum of their m_eff;
        see Solve): how much the data decide them.
    profiled_prior_chi2 : float
        The part of prior_chi2 of the values solved 'profiled' (see
        Solve.likelihood).
    profiled_nnuisance : float
        The part of nnuisance of the values solved 'profiled'.
    solved : dict
        The values of the solved elements, by element name (see
        ParamSpace.evaluate).
    """
    merits: Merits
    data_chi2: float
    noise_chi2: float
    prior_chi2: float
    nnuisance: float
    profiled_prior_chi2: float
    profiled_nnuisance: float
    solved: dict[str, float]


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
    (e.g. a prediction of a band without data, at the values a fit finds)
    are evaluated by who wants them (see GroupPlan.model_h, and the
    outputs of a setup).

    The elements of parameters can be solved at each evaluation, rather
    than fitted (see Solve and ParamSpace): those that the models are
    linear in, in blocks solved together. The plan of the group gives the
    models as linear in them, and the comparisons weigh their pieces (see
    Comparison.linear_form and Comparison.weighted_pieces). A flux scale
    of an observation (see ObservationSky; ScaleBlock): the model is
    evaluated with it at 1, the comparison of the observation gives its
    sums, its solve its values, and the comparison then compares the model
    times them (see Comparison.evaluate). Amplitudes of the light of
    components (see Component.light_amplitudes; AmplitudeBlock), solved
    together where their parts of the model fall on the same data (in one
    or several observations): the plan gives the models with them at 0
    and the piece of each (see GroupPlan.amplitude_pieces), and the models
    are evaluated at their values. They do not go with a solved flux scale
    of the same observation (the model is then not linear in both). The
    weights of the orbits of the stars of a spheroid (see
    Component.orbit_weights; OrbitBlock): the models of the observations
    with data that see the stars are linear in them in the series of
    their data (see OrbitRecording), which it compares with the data in
    place of the models of their plans (see model_h). The values are
    solved from the observations with data alone. The priors of the
    solved values add residuals after those of the data; the
    log-likelihood has the values integrated out, or at their best values
    (see Solve). They are nuisance parameters (see
    ObjectiveEvaluation.nnuisance); an evaluation gives their values (see
    evaluate).

    Its memory on the devices (and the host) is allocated on the first
    evaluation, and released by close, or when Python collects it. An
    objective is a context manager that closes on exit: fitters can keep
    it alive after a fit (e.g. lmfit, in reference cycles), with its
    memory, until Python collects it. A copy of it (e.g. pickled for
    another process) is an objective of a copy of its plan (see
    GroupPlan), with memory of its own.

    The methods for fitters return totals over all observations and new
    arrays (chi2, log_likelihood, aicp, merits, residuals). The others
    return a value or the arrays of each observation it compares (see
    observations), which are overwritten by the next evaluation.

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
        If no observation has data, the likelihoods are of another group,
        the comparison of an observation cannot be made (see Comparison),
        or a solved element is neither of the flux scale of an observation
        with data whose comparison can solve it (see
        Comparison.pointwise_form), nor an amplitude of the light that the
        models of observations with data are linear in (see
        Component.light_amplitudes, ObservationSky.linear_in_light and
        Comparison.linear_form), nor a weight of orbits; or the weights of
        the orbits of stars that observations with data see are not solved
        (see OrbitBlock).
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
        self._solves = dict(solves or {})
        # The blocks solved before the models, and the flux scales, solved
        # after them (see make_blocks)
        self._basis_blocks, self._scales = make_blocks(
            group_plan, self._comparisons, self._solves)
        # Every block, in the order of their values (see evaluate)
        self._blocks: tuple[Block, ...] = (
            *self._scales.blocks(), *self._basis_blocks)
        self._reset_memory()

    def _reset_memory(self) -> None:
        """
        Drop its memory (see prepare and close): the next evaluation
        allocates it again.
        """
        for comparison_ in self._comparisons.values():
            comparison_.close()
        for block in self._blocks:
            block.close()
        self._scales.close()
        # The solution of each block of the last evaluation
        self._solutions: dict[Block, Solution] = {}
        # The memory is allocated on the first evaluation (see prepare)
        self._prepared = False

    def __reduce__(self) -> tuple[type, tuple]:
        # (copies make their memory again)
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

    def with_datasets(self, datasets: Sequence[Dataset]) -> 'Objective':
        """
        Return a copy of it with other data of the observations it compares
        (e.g. those of a bootstrap): one dataset for each, in the order of
        observations, for which its observations are made (see
        Observation.for_data). Its plan shares what it can with its own
        (see GroupPlan.for_datasets), and its comparisons share what they
        can with its own (see Comparison.share): e.g. the refits of a
        bootstrap work out the whitening of correlated noise once.

        Raises
        ------
        ValueError
            If there is not one dataset for each observation it compares,
            or a dataset does not suit its observation or its likelihood.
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
        for i, comparison_ in objective._comparisons.items():
            comparison_.share(self._comparisons[i])
        return objective

    def close(self) -> None:
        """
        Release its memory on the devices and the host now, rather than
        when Python collects it (e.g. hundreds of megabytes of the whitening
        of correlated noise, see LikelihoodGauss; the samples of orbits, see
        OrbitRecording), with that of its plan (see GroupPlan.close). The
        next evaluation allocates it again.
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
        Allocate its memory, and prepare the comparisons (see
        Comparison.prepare; e.g. they work out the whitening of correlated
        noise). The first evaluation calls it; it does nothing once done
        (until close).
        """
        if self._prepared:
            return
        for comparison_ in self._comparisons.values():
            comparison_.prepare()
        self._scales.prepare()
        self._prepared = True

    def chi2(
            self,
            params: ParamValues,
            out_extra: Extras | None = None
    ) -> float:
        """
        Return the chi-square of all observations: the sum of their squared
        weighted residuals (with those of the priors of solved values and
        the noise residuals, if any; see residuals).

        Parameters
        ----------
        params : ParamValues
            The parameters of the models, prefixed (see pdescs).
        out_extra : Extras, optional
            Where the extra outputs of the models go, if wanted.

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
        Return the log-likelihood of all observations: -chi2 / 2, and with
        solved values, their integral (see Solve). The part of the Gaussian
        normalisation that depends only on the errors of the data is left
        out (with a fitted noise, the rest is in the chi-square, as its
        noise residuals).

        Parameters
        ----------
        params : ParamValues
            The parameters of the models, prefixed (see pdescs).
        out_extra : Extras, optional
            Where the extra outputs of the models go, if wanted.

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
        solved values are regularised by their priors (e.g. the weights of
        orbits), the lower, the better: the chi-square alone prefers the
        weakest regularisation, which fits the noise. Without solved
        values, it is the chi-square.

        Parameters
        ----------
        params : ParamValues
            The parameters of the models, prefixed (see pdescs).
        out_extra : Extras, optional
            Where the extra outputs of the models go, if wanted.

        Returns
        -------
        float
            The AICp.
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
        """
        self._update_residual_d(params, out_extra)
        return self._evaluation()

    def _evaluation(self) -> ObjectiveEvaluation:
        """
        Return the evaluation of the residuals last evaluated (see
        evaluate).
        """
        comparisons = self._comparisons.values()
        with self._group_plan.timers().measure('objective_residual_sum_eval'):
            data_chi2 = float(sum(
                comparison_.chi2() for comparison_ in comparisons))
        prior_chi2 = float(sum(
            np.sum(residuals ** 2) for residuals in self._solve_residuals()))
        chi2 = data_chi2 + prior_chi2
        # (the noise residuals of fitted scales hold a constant of their
        # scale_min, which the log-likelihood and the AICp leave out)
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
            prior_chi2=prior_chi2, nnuisance=nnuisance,
            profiled_prior_chi2=float(sum(
                np.sum(solution.residuals ** 2) for solution in profiled)),
            profiled_nnuisance=float(sum(
                solution.m_eff for solution in profiled)),
            solved=self._solved_values())

    def residuals(
            self,
            params: ParamValues,
            out_extra: Extras | None = None
    ) -> np.ndarray:
        """
        Return the weighted residuals of all observations, one after the
        other, in a new array (in float64; see residual_vector_h for each
        observation), after them the residuals of the priors of the solved
        values (see Solve), and then the noise residuals of each
        observation (see LikelihoodGauss), if any.

        Parameters
        ----------
        params : ParamValues
            The parameters of the models, prefixed (see pdescs).
        out_extra : Extras, optional
            Where the extra outputs of the models go, if wanted.

        Returns
        -------
        np.ndarray
            The residuals (a new array on every call: solvers that keep
            the residuals of earlier calls, e.g. scipy's least_squares,
            need one).

        Raises
        ------
        ValueError
            If an observation gives no residuals (see require_residuals).
        """
        self.require_residuals()
        vectors = self.residual_vector_h(params, out_extra)
        noise = [c.noise_residuals() for c in self._comparisons.values()]
        return np.concatenate(
            [*vectors, *self._solve_residuals(), *noise], dtype=np.float64)

    def residuals_and_merits(
            self,
            params: ParamValues,
            out_extra: Extras | None = None
    ) -> tuple[np.ndarray, Merits]:
        """
        Return the weighted residuals (see residuals) and the merits (see
        merits) of one evaluation of the models.

        Parameters
        ----------
        params : ParamValues
            The parameters of the models, prefixed (see pdescs).
        out_extra : Extras, optional
            Where the extra outputs of the models go, if wanted.

        Returns
        -------
        np.ndarray
            The residuals (a new array).
        Merits
            The merits.
        """
        residuals = self.residuals(params, out_extra)
        return residuals, self._evaluation().merits

    def pointwise_log_likelihood(self, params: ParamValues) -> np.ndarray:
        """
        Return the log-likelihood of each data point of all observations
        that counts (see Comparison.counted; not the values the data mask),
        in the order of residuals: -r^2 / 2 of its weighted residual r, so
        that they sum to the log-likelihood (see log_likelihood); for
        comparisons of models that leave points out (e.g. analysis.loo).
        With correlated noise, the points are the components of the
        whitening, not the pixels.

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
        NotImplementedError
            If an observation fits its noise, or values are solved (see
            Solve), whose terms are sums over many points.
        ValueError
            If an observation gives no residuals (see require_residuals).
        """
        comparisons = self._comparisons.values()
        if self._blocks or any(c.noise_residuals().size for c in comparisons):
            raise NotImplementedError(
                "the log-likelihood of each point is not given with a fitted "
                "noise or solved values (e.g. flux scales): their terms are "
                "sums over many points")
        counted = np.concatenate([c.counted() for c in comparisons])
        return -0.5 * self.residuals(params)[counted] ** 2

    def _noise_chi2(self) -> float:
        """
        Return the sum of the squared noise residuals of all observations
        (see LikelihoodGauss), of the last evaluation.
        """
        return float(sum(
            np.sum(c.noise_residuals() ** 2)
            for c in self._comparisons.values()))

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
        # m_eff: 1 decided by the data, 0 by its prior or at its minimum),
        # not as 1: a value its data decide uses up a degree of freedom,
        # and the residual of its prior, about 0 then, is not a residual
        # of the data (see nresiduals). Counting it as 1 with its prior
        # residual as a residual (net 0) left the degrees of freedom too
        # large by about 1 for each value the data decide.
        return float(sum(
            solution.m_eff for solution in self._solutions.values()))

    def nresiduals(self) -> int:
        """
        Return the number of residuals of the data that count: those of the
        comparisons (see Comparison.nresiduals); not the residuals of the
        priors of solved values (see ObjectiveEvaluation.nnuisance), nor
        the noise residuals (see LikelihoodGauss), which are not of the
        data.
        """
        return sum(c.nresiduals() for c in self._comparisons.values())

    def nindependent(self) -> float:
        """
        Return the number of independent residuals that the residuals are
        worth (see nresiduals): the chi-square that the noise of the data
        gives them on average, one for each that counts, but those of the
        data items whose noise is correlated, which are worth fewer (see
        Whitening). The degrees of freedom of a fit are of them. It works
        out the whitening of the residuals, if not yet (see prepare).
        """
        self.prepare()
        return sum(c.nindependent() for c in self._comparisons.values())

    def ncensored(self) -> int:
        """
        Return the number of the residuals of censored values (see
        Comparison.censored_chi2), among nresiduals.
        """
        return sum(c.ncensored() for c in self._comparisons.values())

    def censored_chi2(self) -> float:
        """
        Return the part of the chi-square of the data of the last
        evaluation of censored values (see Comparison.censored_chi2).
        """
        return float(sum(
            c.censored_chi2() for c in self._comparisons.values()))

    def dof(self, nfitted: float) -> float:
        """
        Return the degrees of freedom of a fit of nfitted values (its free
        elements, and the effective number of its solved values, see
        ObjectiveEvaluation.nnuisance): the independent residuals of the
        data (see nindependent), but those of censored values (see
        censored_chi2), less nfitted.
        """
        return self.nindependent() - self.ncensored() - nfitted

    def reduced_chi2(self, nfitted: float) -> float:
        """
        Return the reduced chi-square of the data of the last evaluation
        (see evaluate), of a fit of nfitted values (see dof): the
        chi-square of the data over the degrees of freedom; NaN without
        any.
        """
        dof = self.dof(nfitted)
        return self._data_chi2(self._comparisons.values()) / dof \
            if dof > 0 else np.nan

    def observation_reduced_chi2(self) -> dict[int, float]:
        """
        Return the reduced chi-square of the data of each observation that
        it compares, of the last evaluation, by its index in the group
        (see observations): the chi-square of its data (as reduced_chi2)
        over its independent residuals but those of censored values (no
        fitted values count against one observation: they are shared by
        all); NaN without any.
        """
        result = {}
        for i, comparison_ in self._comparisons.items():
            count = comparison_.nindependent() - comparison_.ncensored()
            result[i] = self._data_chi2([comparison_]) / count \
                if count > 0 else np.nan
        return result

    @staticmethod
    def _data_chi2(comparisons: Iterable[Comparison]) -> float:
        """
        Return the chi-square of the data of comparisons, of the last
        evaluation: without the noise residuals of a fitted noise, nor the
        residuals of censored values, nor those of the priors of solved
        values, which are not of the data.
        """
        # (of the data alone: the residuals of the priors of solved values
        # are not of the data, as the degrees of freedom leave out their
        # nnuisance, nor the noise residuals of a fitted noise; with them,
        # it was ~13 for ~2.5 in a Schwarzschild fit, and it scales the
        # covariance. Nor of censored values, the probabilities of being
        # below their limits, ~0 well below them, which with a degree of
        # freedom each made a fit of a moment map with upper limits look
        # of errors overestimated, 0.72, for errors underestimated, 1.32)
        return float(sum(
            c.chi2() - np.sum(c.noise_residuals() ** 2) - c.censored_chi2()
            for c in comparisons))

    def _solve_residuals(self) -> list[np.ndarray]:
        """
        Return the residuals of the priors of the solved values of the last
        evaluation, of each solve.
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
        residuals (e.g. a user likelihood of the log-likelihood; see
        LikelihoodUser), which least squares need.

        Raises
        ------
        ValueError
            If an observation gives no residuals.
        """
        for i, comparison_ in self._comparisons.items():
            if not comparison_.gives_residuals():
                raise ValueError(
                    f"the likelihood of observation "
                    f"{self._group.observation_label(i)} is a function of "
                    f"the log-likelihood, which has no residuals (e.g. for "
                    f"least squares); give the residuals instead "
                    f"(form 'residuals'), or use another fitter")

    def residual_vector_h(
            self,
            params: ParamValues,
            out_extra: Extras | None = None
    ) -> list[np.ndarray]:
        """
        Return the residuals of each observation it compares (see
        observations), on the host: its data items one after the other, in
        one array that the next evaluation overwrites (without its noise
        residuals; see residuals). They are
        the residuals of its comparison, whose squares sum to its
        chi-square (see Comparison): weighted, and whitened where the
        noise is correlated.

        Parameters
        ----------
        params : ParamValues
            The parameters of the models, prefixed (see pdescs).
        out_extra : Extras, optional
            Where the extra outputs of the models go, if wanted.

        Returns
        -------
        list of np.ndarray
            The residuals of each observation.
        """
        self._update_residual_h(params, out_extra)
        return [c.residual_vector_h() for c in self._comparisons.values()]

    def residual_vector_d(
            self,
            params: ParamValues,
            out_extra: Extras | None = None
    ) -> list[DeviceArray]:
        """
        Return the residuals of each observation, on its device (see
        residual_vector_h).
        """
        self._update_residual_d(params, out_extra)
        return [c.residual_vector_d() for c in self._comparisons.values()]

    def residual_nddata_h(
            self,
            params: ParamValues,
            out_extra: Extras | None = None
    ) -> list[dict[str, np.ndarray]]:
        """
        Return the residuals of each data item of each observation it
        compares, on the host, as arrays of the shape of the data, which
        the next evaluation overwrites (see residual_vector_h).
        """
        self._update_residual_h(params, out_extra)
        return [c.residual_nddata_h() for c in self._comparisons.values()]

    def residual_nddata_d(
            self,
            params: ParamValues,
            out_extra: Extras | None = None
    ) -> list[dict[str, DeviceArray]]:
        """
        Return the residuals of each data item of each observation it
        compares, on its device (see residual_nddata_h).
        """
        self._update_residual_d(params, out_extra)
        return [c.residual_nddata_d() for c in self._comparisons.values()]

    def _update_residual_h(
            self,
            params: ParamValues,
            out_extra: Extras | None = None
    ) -> None:
        """Evaluate the residuals, and copy them to the host."""
        self._update_residual_d(params, out_extra)
        with self._group_plan.timers().measure('objective_residual_d2h'):
            for comparison_ in self._comparisons.values():
                comparison_.copy_to_host()

    def _update_residual_d(
            self,
            params: ParamValues,
            out_extra: Extras | None = None
    ) -> None:
        """
        Evaluate the models, the solved values and the residuals, under the
        lock of the plan of the models (see GroupPlan.lock): the blocks
        solved before the models (see BasisBlock), each at the values of
        those before it, the models at their values (with solved scales
        at 1, see _models_d), and the scales from those models (see
        FluxScales).
        """
        self.prepare()
        group_plan = self._group_plan
        solutions: dict[Block, Solution] = {}
        with group_plan.lock():
            values = self._scales.neutral(params)
            for block in self._basis_blocks:
                solutions[block] = solution = block.solve(values)
                values = block.solved(values, solution)
            models = self._models_d(values, out_extra, self._observed)
            with group_plan.timers().measure('objective_residual_eval'):
                scaled, scales = self._scales.solve(models, values)
                solutions |= scaled
                for i, comparison_ in self._comparisons.items():
                    comparison_.evaluate(models[i], values, scales.get(i, {}))
        self._solutions = solutions

    def model_h(
            self,
            params: ParamValues,
            out_extra: Extras | None = None
    ) -> list[HostModelData]:
        """
        Evaluate the model data of every observation of the group as it
        compares them with their data, on the host, in new arrays: those
        that its blocks give (e.g. the orbits in the series of the data,
        see OrbitBlock), and the others as the plan evaluates them (see
        GroupPlan.model_h). The values of the parameters must have those of
        the solved elements (see evaluate and ObjectiveEvaluation.solved),
        which the models take.

        Parameters
        ----------
        params : ParamValues
            The parameters of the models, prefixed (see pdescs), with the
            values of the solved elements.
        out_extra : Extras, optional
            Where the extra outputs of the models go, if wanted (see
            GroupPlan.model_d).

        Returns
        -------
        list of HostModelData
            The model data of each observation.
        """
        group_plan = self._group_plan
        with group_plan.lock():
            models = self._models_d(
                params, out_extra, range(self._group.nobservations()))
            return [
                {key: ModelItem._make(
                    None if array is None else driver.mem_copy_d2h(array)
                    for array in item)
                 for key, item in model.items()}
                for model, driver in zip(
                    models, group_plan.observation_drivers())]

    def _models_d(
            self,
            values: ParamValues,
            out_extra: Extras | None,
            observations: Iterable[int]
    ) -> list[ModelData]:
        """
        Return the model data of the observations of the given indices as
        it compares them, on their drivers, at the values of the parameters
        with those of the solved elements (by index; the others as they
        were): those that its blocks give (see BasisBlock.models), and the
        others evaluated by the plan (see GroupPlan.model_d), which
        evaluates the given ones too for their extra outputs, if wanted.
        The caller holds the lock of the plan.
        """
        given: dict[int, ModelData] = {}
        for block in self._basis_blocks:
            given |= block.models(values)
        observations = list(observations)
        evaluated = observations if out_extra is not None \
            else [i for i in observations if i not in given]
        models = list(self._group_plan.model_d(values, out_extra, evaluated))
        for i, model in given.items():
            models[i] = model
        return models
