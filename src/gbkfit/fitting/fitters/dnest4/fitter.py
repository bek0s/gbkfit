"""
The DNest4 diffusive nested sampler, which also varies the number of
rows of tables of parameters.
"""

import math
import tempfile
import time
import typing
from collections.abc import Mapping
from typing import Annotated, Any

import numpy as np
from annotated_types import Ge, Gt
from pydantic import PositiveInt

from gbkfit.config import Seed, check_options, config_path
from gbkfit.control import Stopped
from gbkfit.fitting.base import (
    FitRun, Fitter, FitterInfo, NoSolutionError)
from gbkfit.fitting.fitparams import FitParam, FitParamPrior
from gbkfit.fitting.fitters._detail import (
    LOWEST_LOG_LIKELIHOOD, library_seed)
from gbkfit.fitting.fitters._tables import TableLayout, table_layout
from gbkfit.fitting.problem import FitProblem
from gbkfit.fitting.progress import FitWork
from gbkfit.fitting.result import Evidence
from gbkfit.fitting.uncertainty import UncertaintyOptions

from . import _dnest4
from ._output import DNest4Files, DNest4Output, posterior


__all__ = [
    'FitterDNest4'
]


# The least time between two reports of the progress (s)
_PROGRESS_INTERVAL = 10.0


class FitterDNest4(Fitter):
    """
    Diffusive nested sampling with DNest4, which also fits the number of
    rows of tables of parameters (e.g. how many blobs a mixture trait
    has). DNest4 (Brewer et al. 2011; Brewer & Foreman-Mackey 2018)
    varies the number of rows of the tables (see ParamTable): other
    fitters fit every row; it uses from min_rows of them (0 by default)
    to all, with a uniform prior on their number, adding and removing
    rows (new ones drawn from the priors), and gives the posterior of
    their number. The rows it does not use get the empty row of their
    table (e.g. a blob of amplitude 0).

    Only the rows of a table that share all their settings are
    interchangeable, and only they can be dropped: a row with settings
    of its own (see ParamSpace.own_settings: e.g. 'rpt2_r[0]') is always
    used, and so are the rows whose empty columns are not free
    (e.g. blobs of a fixed amplitude), and all those of a table of a
    parameter with a mode.

    The free elements take a prior (or min and max for a uniform prior;
    see FitParamPrior). DNest4 evaluates one point at a time, and saves
    a particle every save_interval steps. It gives the posterior (the
    saved particles, weighted, with NaN in the rows a particle does not
    use), the posterior of the number of rows of each table (diagnostics
    'rows': the probability of each number of rows used, from none to
    all), and the evidence (without priors on several parameters; with
    them, it is not given). Its best solution is the point with the
    lowest chi-square it evaluated. It reports how far it is in saves
    (e.g. 300 of 4000; see FitProgress.done).

    Parameters
    ----------
    particles : int, optional
        The number of particles.
    new_level_interval : int, optional
        The number of points above the top level from which DNest4 makes
        the next level (more: more accurate levels, at more cost).
    save_interval : int, optional
        The steps between two saved particles.
    thread_steps : int, optional
        The steps between two updates of the levels.
    max_levels : int, optional
        The number of levels; 0 (by default): as many as the evidence
        needs.
    backtracking : float, optional
        How far the particles go back down the levels (lambda in Brewer
        et al. 2011).
    beta : float, optional
        How strongly the visits of the levels are made even, once they
        are all made (beta in Brewer et al. 2011).
    max_saves : int, optional
        The number of saved particles at which the run ends.
    min_rows : Mapping[str, int], optional
        The least rows used of tables, by the name of the table: that of
        its parameters without their column (e.g. 'rpt2' of 'rpt2_r'); 0
        by default.
    verbose : bool, optional
        Whether to print the progress: the levels, the saves, the
        evidence so far, and the posterior of the number of rows of each
        table.
    seed : int, optional
        The seed of the random numbers.
    uncertainty : UncertaintyOptions, optional
        How to work out the uncertainty of the best solution (by
        default, none: the samples give it).

    Raises
    ------
    ValueError
        If a number of particles, steps, saves or new_level_interval is
        not positive, backtracking is not positive, max_levels or beta
        is negative, a value of min_rows is negative, or (when it runs)
        min_rows names a table whose rows cannot vary, or asks for more
        rows than a table has.

    References
    ----------
    Brewer, B. J., Partay, L. B., & Csanyi, G. 2011, Stat. Comput.,
        21, 649 (diffusive nested sampling)
    Brewer, B. J., & Foreman-Mackey, D. 2018, J. Stat. Softw., 86, 7
        (DNest4)
    """

    info = FitterInfo(
        'nested', ('posterior', 'evidence'), batches=False,
        fit_param_class=FitParamPrior)

    config_titles = dict(
        particles='Particles',
        new_level_interval='Points per new level',
        save_interval='Steps between saves',
        thread_steps='Steps between updates',
        max_levels='Levels',
        backtracking='Backtracking',
        beta='Evenness of the levels',
        max_saves='Saves to end at',
        min_rows='Fewest rows of tables',
        verbose='Print the progress')

    @staticmethod
    def type() -> str:
        return 'dnest4'

    @staticmethod
    def type_title() -> str:
        return 'DNest4'

    def libraries(self) -> tuple[str, ...]:
        # DNest4 is built into gbkfit
        return ()

    def work(self, fit_params: Mapping[str, FitParam]) -> FitWork:
        return FitWork(self._save_interval, 'save', self._max_saves)

    def dump(self) -> dict[str, Any]:
        return dict(
            type=self.type(), particles=self._particles,
            new_level_interval=self._new_level_interval,
            save_interval=self._save_interval,
            thread_steps=self._thread_steps, max_levels=self._max_levels,
            backtracking=self._backtracking, beta=self._beta,
            max_saves=self._max_saves, min_rows=self._min_rows,
            verbose=self._verbose) | self.dump_common()

    def __init__(
            self,
            particles: PositiveInt = 5,
            new_level_interval: PositiveInt = 5000,
            save_interval: PositiveInt = 500,
            thread_steps: PositiveInt = 100,
            max_levels: Annotated[int, Ge(0)] = 0,
            backtracking: Annotated[float, Gt(0)] = 10.0,
            beta: Annotated[float, Ge(0)] = 100.0,
            max_saves: PositiveInt = 4000,
            min_rows: Mapping[str, int] | None = None,
            verbose: bool = False,
            seed: Seed = 0,
            uncertainty: UncertaintyOptions | None = None
    ):
        check_options(FitterDNest4.__init__, locals())
        super().__init__(seed, uncertainty)
        min_rows = dict(min_rows or {})
        if negative := [k for k, v in min_rows.items() if not v >= 0]:
            with config_path('min_rows'):
                raise ValueError(
                    f"must be at least 0; it is not for {negative}")
        self._particles = particles
        self._new_level_interval = new_level_interval
        self._save_interval = save_interval
        self._thread_steps = thread_steps
        self._max_levels = max_levels
        self._backtracking = backtracking
        self._beta = beta
        self._max_saves = max_saves
        self._min_rows = min_rows
        self._verbose = verbose

    def _run(
            self,
            problem: FitProblem,
            fit_params: list[FitParam],
            rng: np.random.Generator
    ) -> FitRun:
        params = typing.cast(list[FitParamPrior], fit_params)
        layout = table_layout(
            problem.params(), problem.names(),
            [float(p.prior().ppf(0.5)) for p in params], self._min_rows)
        unused_values = layout.unused_values()
        stopped = False
        with tempfile.TemporaryDirectory(prefix='gbkfit-dnest4-') as path:
            files = DNest4Files(path)
            progress = _Progress(
                problem, files, layout, self._max_saves, self._verbose)

            # Of the coordinates of the fixed elements, and of the rows
            # used of each table
            def log_likelihood(
                    fixed: np.ndarray,
                    rows: list[np.ndarray]
            ) -> float:
                progress()
                x = problem.prior_transform(layout.place(fixed, rows, 0.5))
                unused = layout.unused([len(r) for r in rows])
                x[unused] = unused_values[unused]
                value = problem.nested_log_likelihood(x)
                # DNest4 takes only finite values
                return (value if math.isfinite(value)
                        else LOWEST_LOG_LIKELIHOOD)

            try:
                _dnest4.run(
                    len(layout.fixed), [len(t.columns) for t in layout.tables],
                    [t.rows() for t in layout.tables], log_likelihood,
                    particles=self._particles,
                    new_level_interval=self._new_level_interval,
                    save_interval=self._save_interval,
                    thread_steps=self._thread_steps,
                    max_levels=self._max_levels, lambda_=self._backtracking,
                    beta=self._beta, max_saves=self._max_saves,
                    seed=library_seed(rng),
                    sample_file=files.sample(),
                    sample_info_file=files.sample_info(),
                    levels_file=files.levels())
            except Stopped:
                stopped = True
            output = files.read()
        nsaves = len(output.info)
        if not nsaves:
            raise Stopped("dnest4 was stopped before its first save")
        post = posterior(output, rng)
        samples, unused, counts = _samples(problem, layout, output)
        best = problem.best()
        if best is None:
            raise NoSolutionError("dnest4 found no point with a finite chi2")
        evidence = None
        if not problem.has_joint_priors():
            evidence = Evidence(post.log_z, post.log_z_error)
        message = (
            f'stopped after {nsaves} of {self._max_saves} saves' if stopped
            else f'ran {nsaves} saves')
        return FitRun(
            solutions=[best[0]],
            success=not stopped,
            message=message,
            samples=samples,
            unused=unused,
            weights=post.weights,
            evidence=evidence,
            diagnostics=dict(
                rows=_rows(layout, counts, post.weights),
                levels=len(output.levels), saves=nsaves,
                information=post.information, ess=post.ess()),
            raw=output)


class _Progress:
    """
    The progress of a run of DNest4, from its files, at most every
    _PROGRESS_INTERVAL seconds: its saves, as how far the problem is
    (see FitProblem.set_done), and printed in full if verbose
    (see FitterDNest4).
    """

    def __init__(
            self,
            problem: FitProblem,
            files: DNest4Files,
            layout: TableLayout,
            max_saves: int,
            verbose: bool
    ):
        self._problem = problem
        self._files = files
        self._layout = layout
        self._max_saves = max_saves
        self._verbose = verbose
        self._last = time.perf_counter()

    def __call__(self) -> None:
        now = time.perf_counter()
        if now - self._last < _PROGRESS_INTERVAL:
            return
        self._last = now
        output = self._files.read()
        if not len(output.info):
            return
        self._problem.set_done(len(output.info), self._max_saves, 'saves')
        if not self._verbose:
            return
        # The weights at even steps of log X: no random numbers of the
        # fit are used
        post = posterior(output, None)
        _, counts = _coordinates(self._layout, output.samples)
        rows = ', '.join(
            f'{name} {np.round(p, 3).tolist()}' for name, p in
            _rows(self._layout, counts, post.weights).items())
        print(
            f'dnest4: {self._problem.nevals()} evaluations, '
            f'{len(output.levels) - 1} levels (top log-likelihood '
            f'{output.levels[-1, 1]:.2f}), {len(output.info)} saves, '
            f'log Z {post.log_z:.2f}, ESS {post.ess():.0f}'
            + (f'; P(rows): {rows}' if rows else ''), flush=True)


def _coordinates(
        layout: TableLayout,
        samples: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the coordinates of the free elements of the saved particles
    (one per row, 0.5 in the rows of a table a particle does not use),
    and the number of rows of each table each uses (particles, tables).
    """
    nfixed = len(layout.fixed)
    coordinates = np.empty((len(samples), layout.ndim))
    counts = np.empty((len(samples), len(layout.tables)), dtype=int)
    for i, sample in enumerate(samples):
        start = nfixed
        rows = []
        for table in layout.tables:
            size = table.rows() * len(table.columns)
            cells = sample[start + 1:start + 1 + size]
            rows.append(cells.reshape(table.rows(), -1)[:int(sample[start])])
            start += 1 + size
        coordinates[i] = layout.place(sample[:nfixed], rows, 0.5)
        counts[i] = [len(r) for r in rows]
    return coordinates, counts


def _samples(
        problem: FitProblem,
        layout: TableLayout,
        output: DNest4Output
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Return the free values of the saved particles (one per row, those of
    an unused row of a table in the rows a particle does not use, as its
    likelihood was evaluated), which free elements each does not use,
    and the number of rows of each table each uses (particles, tables).
    """
    coordinates, counts = _coordinates(layout, output.samples)
    samples = problem.prior_transform(coordinates)
    unused = np.array([layout.unused(count) for count in counts])
    samples[unused] = np.broadcast_to(
        layout.unused_values(), samples.shape)[unused]
    return samples, unused, counts


def _rows(
        layout: TableLayout,
        counts: np.ndarray,
        weights: np.ndarray
) -> dict[str, list[float]]:
    """
    Return the posterior of the number of rows used of each table: the
    probability of each number, from none to all its rows.
    """
    return {
        table.name: np.bincount(
            table.always + counts[:, i], weights=weights,
            minlength=table.always + table.rows() + 1).tolist()
        for i, table in enumerate(layout.tables)}
