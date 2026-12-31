"""
The setups of GBKFIT: galaxies, their observations and their parameters
set up on drivers (see Setup), and their evaluations.
"""

import copy
import dataclasses
import logging
from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Self

from annotated_types import Ge
from pydantic import PositiveInt

from gbkfit.config import Seed, Serializable, check_options
from gbkfit.control import StopControl
from gbkfit.dataset import Dataset
from gbkfit.driver import Driver
from gbkfit.fitting import (
    Bootstrap, BootstrapOptions, EvaluationLog, Fitter, FitResult,
    FitWarning, ProgressObserver, SubFitLog, run_bootstrap)
from gbkfit.objective import Likelihoods, Objective, ObjectiveEvaluation
from gbkfit.observation import GroupPlan, ObservationGroup, draw_mocks
from gbkfit.outputs import Output
from gbkfit.parallel import WorkerPool, Workers
from gbkfit.params import EvaluationError, ParamSpace, ParamValues
from gbkfit.utils import iterutils
from ._dump import dump_setup
from ._outputs import (
    data_outputs, evaluation_outputs, unlit, warn_no_light,
    warn_state_problems, warn_value_problems)


__all__ = [
    'MockOptions',
    'Setup',
    'SetupEvaluation'
]


_log = logging.getLogger(__name__)

# Why a configuration without data cannot be fitted (see fit_refusal)
_NO_DATA = "a fit needs data, and no observation has any"

# The families of the fitters that start from the values of the free
# elements (see FitterInfo): the others draw their starts
_START_FROM_VALUES = ('least_squares', 'optimizer')


def fit_refusal(
        fitter: Fitter | None, has_data: bool, params: ParamSpace
) -> str | None:
    """
    Return why a setup of a fitter and parameters cannot be fitted: it
    has no fitter, no observation has data, or no parameter is free;
    None if it can be.
    """
    if fitter is None:
        return "a fit needs a fitter (section 'fitter')"
    if not has_data:
        return _NO_DATA
    if not params.free_properties():
        return "a fit needs a free parameter, and none is"
    return None


@dataclasses.dataclass(frozen=True)
class SetupEvaluation:
    """
    An evaluation of a setup at values of its free elements
    (see Setup.evaluate).

    Attributes
    ----------
    values : ParamValues
        The values of all parameters, with those of the solved elements
        that the objective solves there (without an objective, their
        values without data; see Solve.default).
    objective : ObjectiveEvaluation or None
        The evaluation of the objective there (its merits, the parts of
        its chi-square, and the solved values), or None without an
        objective.
    """
    values: ParamValues
    objective: ObjectiveEvaluation | None


class MockOptions(Serializable):
    """
    The options of mock data of the observations of a setup (its
    section 'mock'; see Setup.mock and draw_mocks): how many, and their
    random numbers. The noise of
    the mock data of each observation is its own (see Observation: its
    option noise; by default, that of the errors of its data). Fits of
    the mock data compare them with the models under the likelihoods of
    the setup (see Likelihoods), which a setup of mock data can give for
    them.

    Parameters
    ----------
    nmocks : int, optional
        The number of mock datasets of each observation.
    nsamples : int, optional
        The number of draws of the errors of measured data
        (e.g. moments; see draw_mocks).
    seed : int, optional
        The seed of the random numbers; the same seed gives the same
        mock data. By default, the mock data differ from run to run.

    Raises
    ------
    ValueError
        If nmocks is below 1, or nsamples below 2.

    Examples
    --------
    Ten mock datasets of each observation, the same from run to run (the
    noise of each in the observation):

    .. code-block:: yaml

        observations:
        - type: pixel_spectra
          noise: {type: gauss, rms: 0.01}
          ...
        mock:
          nmocks: 10
          seed: 1
    """

    def __init__(
            self,
            nmocks: PositiveInt = 1,
            nsamples: Annotated[int, Ge(2)] = 100,
            seed: Seed | None = None
    ):
        check_options(MockOptions.__init__, locals())
        self._nmocks = nmocks
        self._nsamples = nsamples
        self._seed = seed

    def dump(self) -> dict[str, Any]:
        """Dump the options to their configuration."""
        info: dict[str, Any] = dict(
            nmocks=self._nmocks, nsamples=self._nsamples)
        if self._seed is not None:
            info['seed'] = self._seed
        return info

    def nmocks(self) -> int:
        """Return the number of mock datasets of each observation."""
        return self._nmocks

    def nsamples(self) -> int:
        """Return the number of draws of the errors of measured data."""
        return self._nsamples

    def seed(self) -> int | None:
        """Return the seed of the random numbers, if any."""
        return self._seed


class Setup:
    """
    Galaxies, their observations and their parameters, set up on
    drivers: the plan of the group (see ObservationGroup.plan), the
    parameters, the likelihoods of the observations, the objective if an
    observation has data, the fitter if given, workers of copies of the
    objective if given and it has one (see WorkerPool), and the options
    of mock data and of a bootstrap if given. load sets up a
    configuration as one. A fitter, workers or a bootstrap need no data
    until a fit (e.g. a configuration of a fit evaluated to draw mocks).

    The objective compares the observations with data (see Objective),
    and a fit fits them; the models of the others are evaluated with the
    outputs (e.g. a prediction of a band without data, see outputs).

    It holds the memory of its objective and its workers until it is
    closed (see close; e.g. at the end of a with block).

    Parameters
    ----------
    group : ObservationGroup
        The galaxies and their observations.
    params : ParamSpace
        The parameters, of the group and of the likelihoods: of their
        parameters (see ObservationGroup.pdescs and Likelihoods.pdescs),
        and of the constants and functions of the group
        (see ObservationGroup.constants and function_names).
    likelihoods : Likelihoods, optional
        The likelihoods of the observations, of the group, with the data
        of each (see Likelihoods); by default Gaussian, without data.
    fitter : Fitter, optional
        The fitter of its fits (see fit).
    driver : Driver, optional
        The driver of the galaxies and the observations; the host by
        default.
    placement : Mapping of str to Driver, optional
        Other drivers of some of them, by their labels; the galaxies
        without mass that it leaves out follow the observations that see
        them (see place_drivers).
    workers : Workers, optional
        The workers of copies of the objective, which evaluate the
        batches of points of fits at once (see Workers.start).
    mock_options : MockOptions, optional
        The options of mock data of the observations (see mock): its
        likelihoods are then those of the fits of the mock data, of
        every observation (see Likelihoods: mocked).
    bootstrap_options : BootstrapOptions, optional
        The options of a bootstrap of a fit (see bootstrap).

    Raises
    ------
    ValueError
        If the parameters are not of the group and the likelihoods, the
        likelihoods are of another group, or not of mock data with
        options of mock data, the fitter cannot fit the parameters
        (see Fitter.check), the options of a bootstrap do not suit the
        data (see BootstrapOptions.check), the group has lenses and a
        free parameter has no reference value, at which the grids of the
        planes behind them are laid out (see ParamSpace.reference), or
        the group cannot be planned (see ObservationGroup.plan).

    Examples
    --------
    >>> observation = ObservationPixelMoments.from_data(dataset)
    >>> group = ObservationGroup(galaxy, observation)
    >>> likelihoods = Likelihoods(
    ...     group, [dataset], LikelihoodGauss(missing_residual=3))
    >>> params = ParamSpace(
    ...     group.pdescs() | likelihoods.pdescs(),
    ...     dict(incl=60, vpt_vt=FreeElement(min=50, max=300)),
    ...     constants=group.constants())
    >>> with Setup(group, params, likelihoods,
    ...            fitter=FitterScipyLeastSquares(),
    ...            driver=DriverCuda()) as setup:
    ...     result = setup.fit()
    """

    def __init__(
            self,
            group: ObservationGroup,
            params: ParamSpace,
            likelihoods: Likelihoods | None = None,
            fitter: Fitter | None = None,
            driver: Driver | None = None,
            placement: Mapping[str, Driver] | None = None,
            workers: Workers | None = None,
            mock_options: MockOptions | None = None,
            bootstrap_options: BootstrapOptions | None = None
    ):
        if likelihoods is None:
            likelihoods = Likelihoods(
                group, mocked=mock_options is not None)
        elif likelihoods.group() is not group:
            raise ValueError(
                "the likelihoods are of another group (see "
                "Likelihoods.with_datasets)")
        elif mock_options is not None and not likelihoods.mocked():
            raise ValueError(
                "the likelihoods of a setup of mock data are those of the "
                "fits of its mock data, of every observation: "
                "Likelihoods(group, ..., mocked=True)")
        if unknown := sorted(
                set(params.function_names()) - set(group.function_names())):
            raise ValueError(
                f"the galaxies have no functions {unknown}; they have "
                f"{list(group.function_names())}")
        self._params = params
        self._fitter = fitter
        self._workers = workers
        self._mock_options = mock_options
        self._bootstrap_options = bootstrap_options
        self._check(likelihoods)
        # The grids of the planes behind lenses are laid out at the
        # reference values of the parameters: e.g. the start of a fit
        self._set_up(
            group.plan(
                driver, placement,
                params.reference() if group.lenses() else None),
            likelihoods)

    def _check(self, likelihoods: Likelihoods) -> None:
        """
        Raise ValueError if its parameters are not those of the group of
        the likelihoods and of the likelihoods, or its fitter or its
        options of a bootstrap do not suit the likelihoods or their
        data.
        """
        params = self._params
        pdescs = likelihoods.group().pdescs() | likelihoods.pdescs()
        if missing := [n for n in pdescs if n not in params.pdescs()]:
            raise ValueError(
                f"the parameters are not those of the group and its "
                f"likelihoods: they lack {missing}")
        if self._fitter is not None:
            self._fitter.check(params, likelihoods)
        options = self._bootstrap_options
        if options is not None and likelihoods.observations():
            options.check(likelihoods, params)

    def _set_up(
            self, group_plan: GroupPlan, likelihoods: Likelihoods
    ) -> None:
        """
        Set up its objective, of the likelihoods on the plan of their
        group, if an observation has data, and its workers.
        """
        self._group_plan = group_plan
        self._likelihoods = likelihoods
        self._objective = None
        self._pool = None
        try:
            if likelihoods.observations():
                _log.info("setting up objective...")
                self._objective = Objective(
                    group_plan, likelihoods, self._params.solves())
            if self._workers is not None and self._objective is not None:
                self._pool = self._workers.start(self._objective)
        # Of any kind, e.g. an interrupt: no one can close a setup that
        # was not made, and the plan holds the memory of devices
        except BaseException:
            self.close()
            raise

    def with_datasets(
            self, datasets: Dataset | Sequence[Dataset | None]
    ) -> Self:
        """
        Return the setup with other data (e.g. of another galaxy, or
        mock data, see mock): its observations made for them
        (see ObservationGroup.for_datasets), and the rest as it is: the
        galaxies (with their distances), the parameters, the
        likelihoods, the fitter, the drivers, the workers and the
        options of mock data and of a bootstrap.

        It shares what it can with this one (see GroupPlan.for_datasets
        and Objective.share): threads that evaluate both at the same
        time wait for each other. Each is closed on its own (see close),
        in any order.

        Parameters
        ----------
        datasets : Dataset or Sequence
            The data of each observation, in their order, None for one
            without, or those of the only one.

        Returns
        -------
        Setup
            The setup.

        Raises
        ------
        InputError
            If a dataset is not of the kind of its observation.
        ValueError
            If there is not one dataset (or None) for each observation,
            the data change the parameters of their observation (e.g.
            the size of a flux scale per spectrum), or do not suit it,
            its likelihood, the fitter or the bootstrap.

        Examples
        --------
        The same fit of many galaxies, one after the other:

        >>> with gbkfit.load('config.yaml') as setup:
        ...     for name, dataset in datasets.items():
        ...         with setup.with_datasets(dataset) as other:
        ...             results[name] = other.fit()
        """
        group_plan = self._group_plan.for_datasets({
            i: dataset
            for i, dataset in enumerate(iterutils.tuplify(datasets))
            if dataset is not None})
        likelihoods = self._likelihoods.with_datasets(
            group_plan.group(), datasets)
        setup = copy.copy(self)
        setup._check(likelihoods)
        setup._set_up(group_plan, likelihoods)
        if setup._objective is not None and self._objective is not None:
            setup._objective.share(self._objective)
        return setup

    def dump(self, filename: str, overwrite: bool = False) -> None:
        """
        Write the setup as a configuration file, which load and the
        command line read, with its data and its other arrays (e.g. the
        image of a PSF) in files beside it, of names that start with its
        own.

        The files that its pieces were made from and that it does not
        hold (e.g. of a user function) stay where they are: the
        configuration has their paths.

        Parameters
        ----------
        filename : str
            The file: JSON if it ends in .json, or else YAML. Its
            directory is made if it does not exist.
        overwrite : bool, optional
            Whether to overwrite existing files.

        Raises
        ------
        FileExistsError
            If the file exists, without overwrite.
        OSError
            If a file cannot be written (e.g. one of its data exists,
            without overwrite).
        TypeError
            If a piece has no configuration (e.g. a likelihood of a
            Python function that is not of a file).

        Examples
        --------
        >>> setup = Setup(group, params, likelihoods, fitter)
        >>> setup.dump('ngc2403/config.yaml')
        >>> with gbkfit.load('ngc2403/config.yaml') as same:
        ...     result = same.fit()
        """
        dump_setup(self, filename, overwrite)

    def group(self) -> ObservationGroup:
        """Return the group: the galaxies and their observations."""
        return self._group_plan.group()

    def group_plan(self) -> GroupPlan:
        """Return the plan of the group."""
        return self._group_plan

    def params(self) -> ParamSpace:
        """Return the parameters."""
        return self._params

    def likelihoods(self) -> Likelihoods:
        """Return the likelihoods of the observations."""
        return self._likelihoods

    def objective(self) -> Objective | None:
        """
        Return the objective (of the observations with data), or None if
        no observation has data.
        """
        return self._objective

    def fitter(self) -> Fitter | None:
        """Return the fitter, if given."""
        return self._fitter

    def workers(self) -> Workers | None:
        """Return the workers, if given (see pool)."""
        return self._workers

    def pool(self) -> WorkerPool | None:
        """
        Return the workers of copies of the objective, if given and it
        has one.
        """
        return self._pool

    def mock_options(self) -> MockOptions | None:
        """Return the options of mock data, if given."""
        return self._mock_options

    def bootstrap_options(self) -> BootstrapOptions | None:
        """Return the options of a bootstrap, if given."""
        return self._bootstrap_options

    def evaluate(
            self, free: Mapping[str, float] | Sequence[float] | None = None
    ) -> SetupEvaluation:
        """
        Evaluate the setup at values of its free elements: the values of
        all parameters, with those of the solved elements, and the
        evaluation of its objective there, if it has one.

        Parameters
        ----------
        free : Mapping of str to float or Sequence of float, optional
            The values of the free elements (see ParamSpace.evaluate);
            by default their option 'value'.

        Returns
        -------
        SetupEvaluation
            The evaluation.

        Raises
        ------
        ValueError
            If values of free elements are missing or unknown.
        ParamEvaluationError
            If the parameters cannot be evaluated there.
        """
        values = self._params.evaluate(free)
        if self._objective is None:
            return SetupEvaluation(values, None)
        evaluation = self._objective.evaluate(values)
        return SetupEvaluation(
            self._params.evaluate(free, evaluation.solved), evaluation)

    def outputs(
            self,
            evaluation: SetupEvaluation,
            data: bool = False,
            extra: bool = False
    ) -> dict[str, Output]:
        """
        Return the outputs of an evaluation, by their paths in a run
        (see evaluation_outputs).

        Parameters
        ----------
        evaluation : SetupEvaluation
            The evaluation (see evaluate).
        data : bool, optional
            Whether to add the data of the observations ('data', 'error'
            and 'data_image'; see data_outputs), which do not change
            with the values.
        extra : bool, optional
            Whether to add the extra outputs of the models ('extra';
            e.g. their cubes at high resolution).

        Returns
        -------
        dict
            The outputs: the models of every observation ('model', and
            their images, 'model_image'), and of an evaluation of the
            objective the residuals of those with data too ('residual',
            'wresidual', 'chi2_residual' and 'residual_image';
            see evaluation_outputs).
        """
        residuals = evaluation.objective is not None
        datasets = self._likelihoods.datasets()
        outputs = evaluation_outputs(
            self._group_plan, datasets, self._objective, evaluation.values,
            model=True, residuals=residuals, extra=extra)
        if data:
            outputs |= data_outputs(self._group_plan, datasets)
        return outputs

    def fit(
            self,
            observers: Sequence[ProgressObserver] = (),
            control: StopControl | None = None,
            log: EvaluationLog | None = None
    ) -> FitResult:
        """
        Fit the data of its objective with its fitter, on its workers if
        it has them (see Fitter.fit): those of the observations with
        data, whose models are evaluated alongside those of the others.
        It warns of the problems of the values of the data
        (see Dataset.value_problems), and if no light of a model falls
        on its observation where the fit starts (see warn_no_light), or,
        among the warnings of the result, at its best solution; there,
        of the options that cut the light of the galaxies too
        (see ObservationGroup.value_problems; those of the start are
        warned of when the setup is loaded). At both, it warns of the
        problems of the states of the galaxies
        (see GroupPlan.state_problems).

        Parameters
        ----------
        observers : Sequence of ProgressObserver, optional
            Who receives the progress of the fit as it runs
            (see FitProgress).
        control : StopControl, optional
            The control of the fit, to stop it.
        log : EvaluationLog, optional
            The log of the evaluations: a new one, or that of a fit to
            resume (with the same objective, parameters and fitter).

        Returns
        -------
        FitResult
            The result.

        Raises
        ------
        ValueError
            If it has no fitter, no observation has data, no parameter
            is free, or the fit cannot start (see Fitter.fit).
        """
        refusal = fit_refusal(
            self._fitter, self._objective is not None, self._params)
        if refusal is not None:
            raise ValueError(refusal)
        warn_value_problems(self.group(), self._likelihoods.datasets())
        if self._fitter.info.family in _START_FROM_VALUES:
            self._fitter.check(self._params, self._objective.likelihoods())
            self._check_start()
        result = self._fitter.fit(
            self._objective, self._params, observers, control, log,
            self._pool)
        best = result.best().values
        messages = unlit(
            self.group(), self._likelihoods.datasets(),
            self._objective.model_h(best))
        return dataclasses.replace(result, warnings=(
            *(FitWarning('no_light', message) for message in messages),
            *result.warnings,
            *(FitWarning('light_cut', str(problem))
              for problem in self.group().value_problems(best)),
            *(FitWarning('unsolved', str(problem))
              for problem in self._group_plan.state_problems(best))))

    def _check_start(self) -> None:
        """
        Warn if, at the values that a fit starts from, no light of a
        model falls on its observation (see warn_no_light) or the states
        of the galaxies have problems (see warn_state_problems). It says
        nothing of values that cannot be evaluated: the fitter does, if
        it cannot start there.
        """
        try:
            evaluation = self.evaluate(self._params.free_reference())
            models = self._objective.model_h(evaluation.values)
        except EvaluationError:
            return
        warn_no_light(self.group(), self._likelihoods.datasets(), models)
        warn_state_problems(self._group_plan, evaluation.values)

    def bootstrap(
            self,
            start: Mapping[str, float],
            observers: Sequence[ProgressObserver] = (),
            control: StopControl | None = None,
            log: SubFitLog | None = None
    ) -> Bootstrap:
        """
        Bootstrap a fit from its best fit by its options, on its workers
        if it has them (see run_bootstrap): the refits use the fitter of
        the options, or else its own.

        Parameters
        ----------
        start : Mapping of str to float
            The best fit: the value of every element
            (see FitSolution.elements).
        observers : Sequence of ProgressObserver, optional
            Who receives its progress, as each refit ends
            (see run_bootstrap).
        control : StopControl, optional
            The control of the bootstrap, to stop it.
        log : SubFitLog, optional
            The log of the refits: a new one, or that of a bootstrap to
            resume.

        Returns
        -------
        Bootstrap
            The bootstrap.

        Raises
        ------
        ValueError
            If it has no options of a bootstrap, no objective (no
            observation has data) or no fitter, or the bootstrap cannot
            run (see run_bootstrap).
        Stopped
            If it was asked to stop (see control).
        """
        options = self._bootstrap_options
        if options is None:
            raise ValueError(
                "a bootstrap needs its options (section 'bootstrap')")
        if self._objective is None:
            raise ValueError(
                "a bootstrap needs data, and no observation has any")
        if self._fitter is None and options.fitter() is None:
            raise ValueError(
                "a bootstrap needs a fitter (section 'fitter', or its "
                "option 'fitter')")
        return run_bootstrap(
            self._objective, self._params, start, self._fitter, options,
            self._pool, control, log, observers)

    def mock(self, values: ParamValues) -> list[list[Dataset]]:
        """
        Draw mock data of its observations at values of the parameters,
        by its options (see MockOptions): their models measured from
        what their instruments record of the models plus noise, with
        their errors (see draw_mocks); an observation without noise of
        its own has that of the errors of its data. A fit of them
        compares them with the models under its likelihoods
        (see likelihoods), its observations made for them
        (see Observation.for_data).

        Parameters
        ----------
        values : ParamValues
            The values of the parameters (see evaluate).

        Returns
        -------
        list of list of Dataset
            The mock data of each mock: a dataset for each observation,
            in their order.

        Raises
        ------
        ValueError
            If it has no options of mock data, or the data cannot be
            drawn (see draw_mocks).
        """
        options = self._mock_options
        if options is None:
            raise ValueError("mock data need their options (section 'mock')")
        return draw_mocks(
            self._group_plan, values, self._likelihoods.datasets(),
            nmocks=options.nmocks(), nsamples=options.nsamples(),
            seed=options.seed())

    def close(self) -> None:
        """
        Release the memory of its objective and its plan (allocated
        again by their next evaluation; see Objective.close and
        GroupPlan.close), and stop its workers.
        """
        if self._pool is not None:
            self._pool.close()
        if self._objective is not None:
            self._objective.close()
        self._group_plan.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
