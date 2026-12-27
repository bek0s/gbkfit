"""
Bootstrap errors: the spread of the best fits of data made of the model
of a fit plus its residuals, redrawn (see run_bootstrap).
"""

import abc
import logging
import math
import time
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Annotated, Any, NamedTuple

import numpy as np
from annotated_types import Ge, Gt, Len

from gbkfit.config import (
    Seed, Serializable, TypedParser, TypedSerializable, check_options,
    config_path)
from gbkfit.dataset import Dataset
from gbkfit.fitting._subfits import Outcome, run_subfits
from gbkfit.fitting.base import Fitter, NoSolutionError
from gbkfit.control import StopControl, Stopped
from gbkfit.fitting.evaluation_log import SubFitLog, fingerprint
from gbkfit.fitting.progress import FitProgress, ProgressObserver
from gbkfit.fitting.result import Bootstrap
from gbkfit.objective import Likelihoods, Objective
from gbkfit.observation import Observation
from gbkfit.params import (
    EvaluationError, ParamEvaluationError, ParamSpace, ParamValues)

if TYPE_CHECKING:
    from gbkfit.parallel import WorkerPool


__all__ = [
    'BootstrapBlocks',
    'BootstrapGauss',
    'BootstrapOptions',
    'BootstrapScheme',
    'bootstrap_scheme_parser',
    'run_bootstrap'
]


_log = logging.getLogger(__name__)

# The size of the blocks that are not given a size, in widths (FWHM) of
# the resolution of the data. Of noise correlated by a beam, blocks of
# one width give 2/3 of the errors of a fit, of two some 80%; wider
# ones give little more, and are fewer.
_BLOCK_WIDTHS = 2


class BootstrapScheme(TypedSerializable, abc.ABC):
    """
    How a bootstrap redraws the residuals of the data of an observation
    (see run_bootstrap), keeping the correlations of the noise
    (e.g. within the beam): each kind of data offers the schemes it can
    (e.g. see Dataset.resample_blocks).
    """

    def of(self, observation: Observation) -> BootstrapScheme:
        """
        Return it for the data of an observation, with what it leaves to
        them (e.g. see BootstrapBlocks); by default, itself. Raises
        ValueError if they do not give it.
        """
        return self

    def summary(self) -> str:
        """Return what it does, in a few words, for a log."""
        return self.type_title().lower()

    def check(self, dataset: Dataset, params: ParamSpace) -> None:
        """
        Raise ValueError unless it suits the data of an observation and
        the parameters (by default, it does).
        """

    @abc.abstractmethod
    def resample(
            self,
            dataset: Dataset,
            residuals: Mapping[str, np.ndarray],
            model: Mapping[str, np.ndarray],
            params: ParamSpace,
            values: ParamValues,
            rng: np.random.Generator
    ) -> dict[str, np.ndarray]:
        """
        Return the residuals of the data of an observation, redrawn.

        Parameters
        ----------
        dataset : Dataset
            The data.
        residuals : Mapping
            The residuals of each data item: NaN where there are none.
        model : Mapping
            The model of each data item, which they are of.
        params : ParamSpace
            The parameters of the fit.
        values : ParamValues
            Their values at the best fit.
        rng : np.random.Generator
            The random numbers.

        Returns
        -------
        dict
            The redrawn residuals of each data item: NaN where it has
            none.

        Raises
        ------
        ValueError
            If the data cannot be redrawn by it.
        """


class BootstrapBlocks(BootstrapScheme):
    """
    Residuals redrawn in blocks: each block takes those of a block drawn
    at random. The blocks are drawn with replacement, from those with
    residuals in all of their values, and their residuals are centred:
    those of a model that misses some light are not (Freedman 1981;
    see Dataset.resample_blocks). Each kind of data says what its blocks
    are (see Dataset.check_blocks; e.g. pixels and channels of a cube).
    Blocks wider than a beam (and than the line spread, in channels)
    keep the correlations of the noise: the errors of blocks of its
    width at half maximum are a third too small, and of twice that a
    fifth.

    Parameters
    ----------
    size : Sequence of float, optional
        The size of the blocks (e.g. x, y and the channels of a cube, in
        pixels and channels); by default, twice the widths at half
        maximum of the PSF and the LSF of the observation, for data on a
        grid (see Observation.resolution).

    Raises
    ------
    ValueError
        If the size is not of positive numbers.

    References
    ----------
    Carlstein, E. 1986, Ann. Statist., 14, 1171 (blocks that do not
        overlap)
    Freedman, D. A. 1981, Ann. Statist., 9, 1218 (centred residuals)
    Kunsch, H. R. 1989, Ann. Statist., 17, 1217
    """

    config_titles = dict(size='Size of the blocks')

    @staticmethod
    def type() -> str:
        return 'blocks'

    @staticmethod
    def type_title() -> str:
        return 'Resampled blocks'

    def dump(self) -> dict[str, Any]:
        info: dict[str, Any] = dict(type=self.type())
        if self._size is not None:
            info['size'] = list(self._size)
        return info

    def __init__(
            self,
            size: Annotated[Sequence[Annotated[float, Gt(0)]], Len(1)]
            | None = None
    ):
        check_options(BootstrapBlocks.__init__, locals())
        self._size = None if size is None else tuple(size)

    def size(self) -> tuple[float, ...] | None:
        """Return the size of the blocks, if given (see of)."""
        return self._size

    def of(self, observation: Observation) -> BootstrapBlocks:
        if self._size is not None:
            return self
        widths = observation.resolution()
        if widths is None:
            raise ValueError(
                f"the data of {observation.type()} are not on a grid: give "
                f"the size of their blocks")
        return BootstrapBlocks(
            [max(1, math.ceil(_BLOCK_WIDTHS * width)) for width in widths])

    def summary(self) -> str:
        return f"blocks of {' x '.join(f'{n:g}' for n in self._size)}"

    def check(self, dataset: Dataset, params: ParamSpace) -> None:
        dataset.check_blocks(self._size)

    def resample(
            self,
            dataset: Dataset,
            residuals: Mapping[str, np.ndarray],
            model: Mapping[str, np.ndarray],
            params: ParamSpace,
            values: ParamValues,
            rng: np.random.Generator
    ) -> dict[str, np.ndarray]:
        return dataset.resample_blocks(residuals, self._size, rng)


class BootstrapGauss(BootstrapScheme):
    """
    Residuals drawn anew from a Gaussian of the noise of each value: a
    parametric bootstrap. Each value of the data is the model plus
    Gaussian noise of its noise (its error, or its fitted noise;
    see run_bootstrap), independent from value to value. It suits e.g.
    the kinematics of Voronoi bins, whose few values have errors of
    their own, too unlike to swap residuals. Noise correlated between
    the values is not drawn so: blocks keep it (see BootstrapBlocks).

    Raises
    ------
    ValueError
        If the noise of a data item is correlated (when it is checked).
    """

    @staticmethod
    def type() -> str:
        return 'gauss'

    @staticmethod
    def type_title() -> str:
        return 'Gaussian noise'

    def dump(self) -> dict[str, Any]:
        return dict(type=self.type())

    def check(self, dataset: Dataset, params: ParamSpace) -> None:
        if correlated := [
                key for key in dataset
                if dataset.noise_correlation(key) is not None]:
            raise ValueError(
                f"the noise of the data items {correlated} is correlated; "
                f"a Gaussian bootstrap draws it independent from value to "
                f"value: redraw it in blocks (type 'blocks')")

    def resample(
            self,
            dataset: Dataset,
            residuals: Mapping[str, np.ndarray],
            model: Mapping[str, np.ndarray],
            params: ParamSpace,
            values: ParamValues,
            rng: np.random.Generator
    ) -> dict[str, np.ndarray]:
        return {
            key: np.where(
                np.isfinite(residual), rng.standard_normal(residual.shape),
                np.nan)
            for key, residual in residuals.items()}


bootstrap_scheme_parser = TypedParser(
    BootstrapScheme, [BootstrapBlocks, BootstrapGauss],
    family='bootstrap_scheme', family_title='Bootstrap scheme')


class BootstrapOptions(Serializable):
    """
    The options of a bootstrap (see run_bootstrap).

    Parameters
    ----------
    nsamples : int, optional
        The number of refits. Some 50 are enough for standard errors
        (Efron & Tibshirani 1993, section 6.4).
    scheme : BootstrapScheme or Mapping of them, optional
        How the residuals of the data of every observation with data are
        redrawn, or of each, by observation name
        (see ObservationGroup.per_observation, and the examples). By
        default, in blocks for data on a grid (see BootstrapBlocks), and
        from the errors of the others (see BootstrapGauss).
    fitter : Fitter, optional
        The fitter of the refits; by default, that of the fit. The
        refits work out no uncertainty.
    seed : int, optional
        The seed of the random numbers of the redrawn residuals; by
        default, that of the fitter of the refits.

    Raises
    ------
    ValueError
        If nsamples is below 2.

    Examples
    --------
    The defaults:

    .. code-block:: yaml

        bootstrap: {}

    One scheme for every observation:

    .. code-block:: yaml

        bootstrap:
          nsamples: 100
          scheme:
            type: gauss

    A scheme for each observation with data, by name:

    .. code-block:: yaml

        bootstrap:
          nsamples: 100
          scheme:
            hi:
              type: blocks
              size: [4, 4, 2]
            halpha:
              type: gauss
    """

    config_titles = dict(
        nsamples='Refits',
        scheme='Residuals redrawn',
        fitter='Fitter of the refits',
        seed='Seed')

    def dump(self) -> dict[str, Any]:
        info: dict[str, Any] = dict(nsamples=self._nsamples)
        if self._scheme is not None:
            info['scheme'] = (
                {name: bootstrap_scheme_parser.dump(item)
                 for name, item in self._scheme.items()}
                if isinstance(self._scheme, dict)
                else bootstrap_scheme_parser.dump(self._scheme))
        if self._fitter is not None:
            info['fitter'] = self._fitter.dump()
        if self._seed is not None:
            info['seed'] = self._seed
        return info

    def __init__(
            self,
            nsamples: Annotated[int, Ge(2)] = 50,
            scheme: BootstrapScheme | Mapping[str, BootstrapScheme]
            | None = None,
            fitter: Fitter | None = None,
            seed: Seed | None = None
    ):
        check_options(BootstrapOptions.__init__, locals())
        self._nsamples = nsamples
        self._scheme = (
            dict(scheme) if isinstance(scheme, Mapping) else scheme)
        self._fitter = fitter
        self._seed = seed

    def nsamples(self) -> int:
        """Return the number of refits."""
        return self._nsamples

    def fitter(self) -> Fitter | None:
        """Return the fitter of the refits, if given."""
        return self._fitter

    def seed(self) -> int | None:
        """Return the seed of the redrawn residuals, if given."""
        return self._seed

    def schemes(self, likelihoods: Likelihoods) -> dict[int, BootstrapScheme]:
        """
        Return the scheme of each observation with data of the group of
        some likelihoods (those a bootstrap refits;
        see Likelihoods.observations), by index, for its data
        (see BootstrapScheme.of).

        Raises
        ------
        ValueError
            If the schemes are given by name, and do not name each
            observation with data
            (see ObservationGroup.per_observation), or a scheme needs
            what the data do not give.
        """
        group, observed = likelihoods.group(), likelihoods.observations()
        observations = group.observations()
        schemes = group.per_observation(self._scheme, 'scheme', observed)

        def default(observation: Observation) -> BootstrapScheme:
            on_grid = observation.resolution() is not None
            return BootstrapBlocks() if on_grid else BootstrapGauss()
        return {
            i: (schemes[i] or default(observations[i])).of(observations[i])
            for i in observed}

    def check(self, likelihoods: Likelihoods, params: ParamSpace) -> None:
        """
        Raise ValueError unless the options suit the observations with
        data of the group of some likelihoods, and its parameters: the
        scheme of each suits its data (see Likelihoods.datasets and
        BootstrapScheme.check), and the fitter of the refits, if given,
        the free properties of the parameters
        (see Fitter.load_fit_params).
        """
        observations = likelihoods.group().observations()
        datasets = likelihoods.datasets()
        with config_path('scheme'):
            schemes = self.schemes(likelihoods)
        for i, scheme in schemes.items():
            name = (
                [observations[i].name()] if isinstance(self._scheme, dict)
                else [])
            with config_path('scheme', *name):
                scheme.check(datasets[i], params)
        if self._fitter is not None:
            with config_path('fitter'):
                self._fitter.load_fit_params(params)


def run_bootstrap(
        objective: Objective,
        params: ParamSpace,
        start: Mapping[str, float],
        fitter: Fitter,
        options: BootstrapOptions,
        pool: WorkerPool | None = None,
        control: StopControl | None = None,
        log: SubFitLog | None = None,
        observers: Sequence[ProgressObserver] = ()
) -> Bootstrap:
    """
    Work out the errors of a fit by a bootstrap: refit data made of the
    model of its best fit plus its residuals redrawn, and take the
    spread of the best fits of the refits (see Bootstrap). Unlike the
    covariance, it takes the noise as the residuals have it: correlated
    (e.g. within the beam), and with what the model misses.

    The data of each refit are m + sigma r*, of the model m of the best
    fit (with the values of its solved elements; see Objective), the
    noise sigma of each value (its error, or its fitted noise; see
    Likelihood.noise), and the residuals in units of it,
    r = (d - m) / sigma, redrawn by the scheme of each observation with
    data (see BootstrapScheme; those without data have none): a residual
    moved from a noisy value to a quiet one takes the noise of the
    latter. The values without a residual keep their data (the masked
    values stay masked, and those missing from the model keep theirs).
    Each refit starts at the best fit (see ParamSpace.with_values), with
    the fitter of the options, or else that of the fit, which works out
    no uncertainty. The refits that fail (the fitter finds no point, or
    the parameters cannot be evaluated) are counted and left out; those
    whose fitter reports no success (e.g. stopped by its budget of
    evaluations) are kept, and flagged (see Bootstrap.converged).

    The fitter of the refits may differ from that of the fit (e.g. least
    squares after a sampler or CMA-ES): the bootstrap tells how the best
    fit moves with the noise, which a fitter that starts there tells if
    it finds the nearby minimum. After a sampler, the errors are then
    those of the best fit, not of the median of the posterior; and a
    local fitter keeps to the minimum of the fit.

    The refits are the sub-fits of the bootstrap: they run at once on
    workers (see WorkerPool), or one after the other, and the bootstrap
    can be stopped (it raises Stopped once the running refits stop) and
    resumed from its log. The residuals of each refit are drawn with a
    random stream of its own (of the seed of the options, or else of the
    refits' fitter), and its fitter has a seed of its own (of another
    stream of it): in any order, the refits refit the same data alike.

    Parameters
    ----------
    objective : Objective
        The objective of the fit.
    params : ParamSpace
        Its parameters.
    start : Mapping
        The value of every element at the best fit, by element name
        (see FitSolution.elements).
    fitter : Fitter
        The fitter of the fit.
    options : BootstrapOptions
        The options.
    pool : WorkerPool, optional
        Workers of copies of the objective, which make the refits at
        once, each on its copy (see WorkerPool.map_lazily).
    control : StopControl, optional
        The control of the bootstrap, to stop it.
    log : SubFitLog, optional
        The log of the refits: a new one, or that of a bootstrap to
        resume, whose refits are taken as they are. It must be of the
        same fit, scheme, fitter and seed; the number of refits can
        differ.
    observers : Sequence of ProgressObserver, optional
        Who receives its progress, as each refit ends: the stage
        'bootstrap', done of total refits (see FitProgress).

    Returns
    -------
    Bootstrap
        The bootstrap.

    Raises
    ------
    ValueError
        If the options do not suit the observations or the parameters
        (see BootstrapOptions.check), the data of an observation cannot
        be redrawn by its scheme (see BootstrapScheme.resample), or the
        log is of another bootstrap (see SubFitLog.begin).
    Stopped
        If it was asked to stop (see control).

    References
    ----------
    Davison, A. C., & Hinkley, D. V. 1997, Bootstrap Methods and their
        Application (residual and parametric bootstraps)
    Efron, B., & Tibshirani, R. J. 1993, An Introduction to the
        Bootstrap
    """
    options.check(objective.likelihoods(), params)
    refitter = (options.fitter() or fitter).without_uncertainty()
    seed = refitter.seed() if options.seed() is None else options.seed()
    # Of the draws of the data of each refit, and of its fitter, of
    # streams of their own
    root = np.random.SeedSequence(seed)
    seeds = root.spawn(options.nsamples())
    fitter_seeds = [
        int(child.generate_state(1)[0])
        for child in root.spawn(options.nsamples())]
    start_params = params.with_values(start)
    # The model that the objective compares with the data: with the
    # values of the solved elements that it solves there
    evaluation = objective.evaluate(start_params.evaluate())
    values = start_params.evaluate(solved=evaluation.solved)
    # Of the observations that the objective compares, those with data
    observed = objective.observations()
    by_index = options.schemes(objective.likelihoods())
    schemes = [by_index[i] for i in observed]
    _log.info(
        "bootstrap of %d refits: %s", options.nsamples(),
        '; '.join(scheme.summary() for scheme in schemes))
    model_data = objective.model_h(values)
    models = [
        {key: item.data.copy() for key, item in model_data[i].items()}
        for i in observed]
    likelihoods = objective.likelihoods()
    noises = [
        {key: likelihoods.of(i).noise(key, dataset[key].error(), values)
         for key in dataset}
        for i, dataset in zip(observed, objective.datasets())]
    residuals = [
        {key: (dataset[key].data() - model[key]) / noise[key]
         for key in dataset}
        for dataset, model, noise in zip(
            objective.datasets(), models, noises)]
    try:
        derived = tuple(params.derived_elements(
            values, objective.group_plan().functions()))
    except ParamEvaluationError:
        derived = ()
    names = tuple(params.kinds()) + derived
    if log is not None:
        log.begin(
            dict(data=fingerprint(objective.datasets()), elements=names,
                 scheme=[bootstrap_scheme_parser.dump(x) for x in schemes],
                 fitter=refitter.dump(),
                 seed=seed),
            evaluation.merits.chi2)

    def make(k: int) -> _Refit:
        rng = np.random.default_rng(seeds[k])
        datasets = []
        for scheme, dataset, residual, model, noise in zip(
                schemes, objective.datasets(), residuals, models, noises):
            drawn = scheme.resample(
                dataset, residual, model, params, values, rng)
            datasets.append(dataset.with_data({
                key: np.where(
                    np.isfinite(drawn[key]),
                    model[key] + noise[key] * drawn[key],
                    dataset[key].data())
                for key in dataset}))
        return _Refit(
            tuple(datasets), start_params,
            refitter.with_seed(fitter_seeds[k]), derived)

    begin = time.perf_counter()
    chi2 = float(evaluation.merits.chi2)
    best = {name: float(start[name]) for name in params.free_elements()}
    ended: list[int] = []
    nevals = 0

    def report(k: int, outcome: Outcome, logged: bool) -> None:
        nonlocal nevals
        ended.append(k)
        nevals += outcome.get('nevals', 0)
        progress = FitProgress(
            'bootstrap', nevals, time.perf_counter() - begin,
            outcome.get('chi2', math.nan), chi2, best, done=len(ended),
            total=options.nsamples(), unit='refits')
        for observer in observers:
            observer(progress)
        refit = f"bootstrap refit {k + 1}/{options.nsamples()}" + (
            " (from the log)" if logged else "")
        if 'error' in outcome:
            _log.warning("%s failed: %s", refit, outcome['error'])
        elif outcome['success']:
            _log.info("%s: chi2 %.6g", refit, outcome['chi2'])
        else:
            _log.warning(
                "%s: chi2 %.6g, kept, but the fitter did not converge: %s",
                refit, outcome['chi2'], outcome['message'])
    outcomes = run_subfits(
        objective, _refit, make, options.nsamples(), pool, control, log,
        report)
    refits = [x for x in outcomes if 'error' not in x]
    rows = [x['row'] for x in refits]
    converged = [x['success'] for x in refits]
    failures = [x['error'] for x in outcomes if 'error' in x]
    return Bootstrap(
        names=names, samples=np.array(rows, dtype=float).reshape(
            -1, len(names)),
        converged=np.array(converged, dtype=bool),
        failures=tuple(failures), options=options.dump(),
        periods=params.periods())


class _Refit(NamedTuple):
    """
    A refit of a bootstrap (see run_bootstrap): its data, the parameters
    at the best fit, its fitter, and the derived values to keep.
    """
    datasets: tuple[Dataset, ...]
    params: ParamSpace
    fitter: Fitter
    derived: tuple[str, ...]


def _refit(
        objective: Objective,
        refit: _Refit,
        control: StopControl
) -> Outcome:
    """
    Make a refit on an objective of the fit (or a copy of it), until the
    control stops it: its outcome, the best fit (the value of each
    element, see ParamSpace.kinds, and of each derived value, its
    chi-square, and whether, and how, its fitter converged), or why it
    failed (the fitter found no point, or the parameters cannot be
    evaluated).

    Raises
    ------
    Stopped
        If the control stopped it.
    """
    # The refits share its whitening of correlated noise;
    # see with_datasets
    objective.prepare()
    try:
        # Closed after the refit: the fitter can keep it alive
        with objective.with_datasets(refit.datasets) as refit_objective:
            result = refit.fitter.fit(
                refit_objective, refit.params, control=control)
    # The parameters fail at the start, or the fitter finds no point
    # with a finite chi-square
    except (EvaluationError, NoSolutionError) as e:
        if control.stopped():
            raise Stopped("the bootstrap was asked to stop") from e
        return dict(error=str(e))
    # A fit asked to stop ends with what it has: not a refit
    if control.stopped():
        raise Stopped("the bootstrap was asked to stop")
    # A refit whose fitter reports no success (e.g. stopped by its
    # budget of evaluations, or stagnating on round-off) is kept, and
    # flagged. A choice: leaving it out would keep only the refits that
    # were easy to fit, a biased sample of the noise. Only refits
    # without a best point at all are failures.
    best = result.best()
    return dict(
        row=[float(best.elements[name]) for name in refit.params.kinds()]
        + [float(best.derived.get(name, np.nan)) for name in refit.derived],
        chi2=float(best.chi2), success=bool(result.success),
        message=str(result.message), nevals=result.nevals)
