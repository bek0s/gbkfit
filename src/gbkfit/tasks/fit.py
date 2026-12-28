"""
The fit task: fit the galaxies of a configuration to its data, and write
the result.
"""

import contextlib
import dataclasses
import logging
import math
import os
import signal
import threading
import time
from collections.abc import Generator, Mapping, Sequence
from typing import Any

from gbkfit.config import FORMAT_VERSION, ConfigError
from gbkfit.control import StopControl, Stopped
import gbkfit.fitting
import gbkfit.outputs
import gbkfit.params
import gbkfit.setup
from gbkfit.setup import ConfigFile, Setup
from gbkfit.utils import numutils
from . import _progress, _runs


__all__ = [
    'bootstrap',
    'fit',
    'resume'
]


_log = logging.getLogger(__name__)


# The paths of products of a fit in its run (see gbkfit.outputs): the
# configuration and the log of the evaluations, to resume it from
_CONFIG = 'config.yaml'
_EVALUATIONS = 'logs/evaluations.bin'
_BOOTSTRAP_LOG = 'logs/bootstrap.jsonl'


def fit(
        config: str,
        output_dir: str | None,
        if_exists: gbkfit.outputs.IfExists,
        evaluation_log: bool = True,
        extra_outputs: bool = False,
        texts: Mapping[str, str] | None = None
) -> None:
    """
    Fit the galaxies of a configuration to its data, and write the
    outputs as a run (see gbkfit.outputs): the configuration
    (config.yaml, kind 'config'), the result in fit/
    (see FitResult.write), the data and the models and residuals at the
    best fit (and the extra outputs of the models, if asked for;
    see Setup.outputs), and fit/restart.yaml ('restart_config'): the
    configuration with the free parameters starting at the best fit, to
    fit again from there (e.g. with another fitter), or to evaluate it
    with its extra outputs. With a section 'workers' (e.g. {type:
    threads, drivers: [names]}), the batches of points of the fitter are
    evaluated at once on copies of the objective (see Workers), e.g. one
    per GPU. As it fits, it shows its progress on the console, writes
    every report of it to logs/progress.jsonl ('progress'), its log to
    logs/gbkfit.log ('log'; see run_log), and the configuration at the
    best fit so far to fit/best.yaml ('best_config'; see _progress),
    from which a stopped fit can start again. In a project, it writes
    the sources of the configuration too (setup.json, 'setup';
    see write_setup).

    With a section 'bootstrap' (see BootstrapOptions), the errors of the
    best fit are then bootstrapped too
    (see gbkfit.fitting.run_bootstrap), after the outputs of the fit are
    written, on its workers if any, and the result is written again with
    the bootstrap; a fit can be bootstrapped later as well
    (see bootstrap).

    Ctrl-C stops the fit, which ends with the best point so far (and the
    chain so far of an MCMC sampler; see Fitter.fit) and is not
    bootstrapped, or the bootstrap, which ends without its result; the
    run is then 'interrupted' (see gbkfit.outputs.Run). A second Ctrl-C
    quits at once. Unless turned off, the evaluations are logged
    (logs/evaluations.bin, 'evaluations'; see EvaluationLog), and so are
    the refits of the bootstrap (logs/bootstrap.jsonl, 'bootstrap_log';
    see SubFitLog), from which a stopped or killed fit resumes
    (see resume).

    Parameters
    ----------
    config : str
        The configuration file (YAML or JSON), which can name pieces of
        its project (see gbkfit.project); its relative paths are
        relative to its section 'root', or else to the folder of its
        project, or else to its directory.
    output_dir : str or None
        The directory of the run; by default (None), the folder of the
        runs of the setup in its project (runs/<name of the setup>;
        see gbkfit.project), or else output.
    if_exists : {'fail', 'overwrite', 'unique'}
        What to do if the directory exists (see gbkfit.outputs.create).
    evaluation_log : bool, optional
        Whether to log the evaluations, to resume from (true by
        default).
    extra_outputs : bool, optional
        Whether to write the extra outputs of the models at the best fit
        too (kind 'extra'; see eval_); False by default.
    texts : Mapping of str to str, optional
        Texts to read in place of the files of the configuration and of
        its pieces, by their absolute paths (see
        gbkfit.setup.read_config and config_texts): e.g. as they were
        when the fit was asked for, if it had to wait.

    Raises
    ------
    ConfigError
        If the configuration is invalid.
    """
    file = _read_config(config, texts)
    directory, if_exists = _runs.run_dir(output_dir, if_exists, file)
    with (gbkfit.outputs.create(directory, 'fit', if_exists) as run,
          _runs.run_log(run)):
        _log.info(f"output will be stored under directory: {run.path}")
        _runs.write_config(run, _CONFIG, 'config', file.config, file.root)
        _runs.write_setup(run, file)
        log = bootstrap_log = None
        if evaluation_log:
            log = gbkfit.fitting.EvaluationLog(run.filename(_EVALUATIONS))
            bootstrap_log = gbkfit.fitting.SubFitLog(
                run.filename(_BOOTSTRAP_LOG))
        with gbkfit.setup.load(file) as setup:
            _fit(
                file.config, file.root, setup, run, log, bootstrap_log,
                extra_outputs)


def resume(output_dir: str, extra_outputs: bool = False) -> None:
    """
    Resume a fit that stopped or was killed, in its run: run it again
    from its configuration, answering the fitter from the log of its
    evaluations while it lasts (see EvaluationLog), and its bootstrap,
    if any, taking the refits of its log (see SubFitLog), and write its
    outputs to the run (see fit). The fit must have had the log; a
    least-squares fit, whose log has no residuals, starts again (fit
    fit/best.yaml instead, to start from its best point).

    Parameters
    ----------
    output_dir : str
        The directory of the run of the fit.
    extra_outputs : bool, optional
        Whether to write the extra outputs of the models at the best fit
        too (see fit); False by default.

    Raises
    ------
    ConfigError
        If the directory is not the run of a fit with a configuration
        and a log, or it is still running; or if the configuration is
        invalid.
    FileNotFoundError
        If a file of the run is missing.
    """
    config, evaluations = _products_of_fit(
        output_dir, 'resume', 'config', 'evaluations')
    file = _read_config(config)
    log = gbkfit.fitting.EvaluationLog.resume(evaluations)
    bootstrap_log = gbkfit.fitting.SubFitLog.resume(os.path.join(
        output_dir, _BOOTSTRAP_LOG))
    # Loaded first: a setup that no longer loads leaves the run as it is
    with (gbkfit.setup.load(file) as setup,
          gbkfit.outputs.reopen(output_dir) as run, _runs.run_log(run)):
        _fit(
            file.config, file.root, setup, run, log, bootstrap_log,
            extra_outputs)


def bootstrap(output_dir: str, config: str) -> None:
    """
    Bootstrap the errors of a fit in its run
    (see gbkfit.fitting.run_bootstrap): rebuild its objective from its
    configuration, refit from its best fit by the section 'bootstrap' of
    a configuration (see BootstrapOptions; the refits use the fitter of
    the fit unless it gives one), and add the bootstrap to the result
    (the entry 'bootstrap' of fit/result.json, and fit/bootstrap.ecsv;
    see FitResult.write), and the configuration, as fit/bootstrap.yaml
    (kind 'bootstrap_config').

    Parameters
    ----------
    output_dir : str
        The directory of the run of the fit.
    config : str
        The configuration file of the bootstrap (YAML or JSON), with
        only the section 'bootstrap'.

    Raises
    ------
    ConfigError
        If the directory is not the run of a fit with a configuration
        and a result, or it is still running; or if a configuration is
        invalid.
    FileNotFoundError
        If a file of the run is missing.
    """
    config_file, _ = _products_of_fit(
        output_dir, 'bootstrap', 'config', 'fit_result')
    file = _read_config(config_file)
    _log.info(f"reading the configuration of the bootstrap: {config}...")
    bootstrap_cfg = gbkfit.setup.read_config(
        config, ('bootstrap',), ()).config
    result = gbkfit.fitting.FitResult.read(gbkfit.outputs.open(output_dir))
    best = result.best()
    # The configuration of the fit, with the section of the bootstrap
    with gbkfit.setup.load(
            file._replace(config=file.config | bootstrap_cfg)) as setup:
        with gbkfit.outputs.reopen(output_dir) as run, _runs.run_log(run):
            control = StopControl()
            with (_stop_on_interrupt(control),
                  _progress.console_progress(_log) as console):
                boot = _bootstrap(setup, best.elements, (console,), control)
            if boot is None:
                return
            dataclasses.replace(result, bootstrap=boot).write(run)
            run.write(
                'fit/bootstrap.yaml', 'bootstrap_config',
                dict(version=FORMAT_VERSION) | bootstrap_cfg)
            _log.info(f"bootstrap:\n{_bootstrap_summary(best, boot)}")


def _products_of_fit(output_dir: str, action: str, *kinds: str) -> list[str]:
    """
    Return the files of the products of the given kinds of the run of a
    fit (to resume it or to bootstrap it: the action).

    Raises
    ------
    ConfigError
        If the directory is not the run of a fit, it is still running,
        or it has not one of each of the products (at output_dir).
    FileNotFoundError
        If their files are missing.
    """
    try:
        run = gbkfit.outputs.open(output_dir)
        if run.task != 'fit':
            raise ValueError(f"it is a run of the task {run.task!r}")
        # Two processes would write one run
        if run.state == 'running':
            raise ValueError(
                "it is still running (one killed on another machine reads "
                "'interrupted' ten minutes after it stopped)")
        files = [run.filename(run.product(kind)) for kind in kinds]
    except (ValueError, LookupError) as e:
        raise ConfigError(
            f"cannot {action} the fit in {output_dir}: {e}",
            ['output_dir']) from e
    if missing := [f for f in files if not os.path.isfile(f)]:
        raise FileNotFoundError(
            f"cannot {action} the fit in {output_dir}: missing {missing}")
    return files


def _read_config(
        config: str, texts: Mapping[str, str] | None = None
) -> ConfigFile:
    """
    Read the configuration of a fit, with texts in place of files, if
    given: of any section (see setup.read_config), of which it uses
    those it needs (e.g. that of a mock of the data is left), and a
    fitter.
    """
    _log.info(f"reading configuration from file: {config}...")
    file = gbkfit.setup.read_config(config, texts=texts)
    if 'fitter' not in file.config:
        raise ConfigError("a fit needs the section 'fitter'")
    return file


def _bootstrap(
        setup: Setup,
        start: dict[str, float],
        observers: Sequence[gbkfit.fitting.ProgressObserver],
        control: StopControl,
        log: gbkfit.fitting.SubFitLog | None = None
) -> gbkfit.fitting.Bootstrap | None:
    """
    Bootstrap a fit of a setup from its best fit (the value of every
    element), its progress reported to the observers, with the log, if
    given (see Setup.bootstrap): the bootstrap, or None if it was
    stopped.
    """
    begin = time.perf_counter()
    try:
        boot = setup.bootstrap(start, observers, control, log)
    except Stopped:
        _log.warning(
            "bootstrap stopped: the result has no bootstrap"
            + ("; resume continues it" if log is not None else ""))
        return None
    _log.info(
        f"bootstrap completed ({len(boot.failures)} refits failed, "
        f"{int((~boot.converged).sum())} kept unconverged; elapsed "
        f"time: {time.perf_counter() - begin:.1f} s)")
    return boot


def _bootstrap_summary(
        solution: gbkfit.fitting.FitSolution, boot: gbkfit.fitting.Bootstrap
) -> str:
    """
    Return a summary of the bootstrap of a solution, for humans: the
    best fit of each free element and derived value, and its standard
    deviation and percentiles over the refits.
    """
    std = boot.std()
    quantiles = boot.summary()
    lines = [
        f"{'name':<16} {'best':>12} {'bootstrap std':>13} "
        f"{'bootstrap 16/50/84':>38}"]
    # The free elements decoded, as the bootstrap gives them
    free = {name: solution.elements[name] for name in solution.free}
    for name, value in (free | solution.derived).items():
        q = quantiles.get(name, (math.nan,) * 3)
        lines.append(
            f"{name:<16} {value:>12.6g} {std.get(name, math.nan):>13.6g} "
            f"{q[0]:>12.6g} {q[1]:>12.6g} {q[2]:>12.6g}")
    return '\n'.join(lines)


def _fit(
        cfg: dict[str, Any],
        root: str,
        setup: Setup,
        run: gbkfit.outputs.RunWriter,
        log: gbkfit.fitting.EvaluationLog | None,
        bootstrap_log: gbkfit.fitting.SubFitLog | None,
        extra_outputs: bool
) -> None:
    """
    Fit the setup of a configuration, and bootstrap it if it asks for
    it, with the logs, if given, and write the outputs to its run, with
    the extra outputs of the models if asked for (see fit).
    """
    params = setup.params()
    _log.info("model-fitting started")

    def write_best(free: dict[str, float]) -> None:
        # The free values of the progress are coded for the parameters
        # with a mode; the configuration starts at those of the
        # elements
        elements = params.element_values(params.evaluate(free))
        _write_config(
            run, 'fit/best.yaml', 'best_config', cfg, root, params, elements)

    progress = _progress.JsonLinesProgress(
        run.filename('logs/progress.jsonl'))
    run.record('logs/progress.jsonl', 'progress', 'jsonl')
    if log is not None:
        run.record(_EVALUATIONS, 'evaluations', 'bin')
    best = _progress.BestValues(write_best)
    control = StopControl()
    try:
        with (_stop_on_interrupt(control),
              _progress.console_progress(_log) as console):
            result = setup.fit((console, progress, best), control, log)
    except Stopped:
        # With no point to keep, the Ctrl-C that stopped it interrupts
        _log.warning(
            "model-fitting stopped before any point with a finite "
            "chi-square")
        raise KeyboardInterrupt from None
    stopped = control.stopped()
    _log.info(
        f"model-fitting {'stopped' if stopped else 'completed'} (elapsed "
        f"time: {result.time:.1f} s)")

    _log.info(f"saving result under '{run.path}'...")
    result.write(run)
    gbkfit.outputs.write_outputs(run, setup.outputs(
        setup.evaluate(result.best().free), data=True,
        extra=extra_outputs).values())
    _write_config(
        run, 'fit/restart.yaml', 'restart_config', cfg, root, params,
        result.best().elements)
    if stopped:
        run.stopped_short()
    if setup.bootstrap_options() is not None and stopped:
        _log.warning(
            "the fit was stopped: it is not bootstrapped (resume it, or "
            "bootstrap it later)")
    elif setup.bootstrap_options() is not None:
        control = StopControl()
        try:
            with (_stop_on_interrupt(control),
                  _progress.console_progress(_log) as console):
                boot = _bootstrap(
                    setup, result.best().elements, (console, progress),
                    control, bootstrap_log)
        finally:
            if bootstrap_log is not None:
                bootstrap_log.close()
                # Written at its first refit
                if os.path.isfile(bootstrap_log.filename()):
                    run.record(_BOOTSTRAP_LOG, 'bootstrap_log', 'jsonl')
        if boot is None:
            run.stopped_short()
        else:
            result = dataclasses.replace(result, bootstrap=boot)
            result.write(run)
    _log.info(f"result:\n{result.summary()}")


@contextlib.contextmanager
def _stop_on_interrupt(control: StopControl) -> Generator[None]:
    """
    While the block runs, make the first Ctrl-C (SIGINT) stop the fit at
    its next evaluation, and a second one quit at once (only in the main
    thread, which receives the signals).
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def stop(signum: int, frame: Any) -> None:
        signal.signal(signal.SIGINT, previous)
        _log.warning("stopping (Ctrl-C again to quit at once)...")
        control.stop()

    previous = signal.signal(signal.SIGINT, stop)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


def _write_config(
        run: gbkfit.outputs.RunWriter,
        path: str,
        kind: str,
        cfg: dict[str, Any],
        root: str,
        params: gbkfit.params.ParamSpace,
        values: dict[str, float]
) -> None:
    """
    Write the configuration with the free parameters starting at the
    given values (by element name) as a product of a run
    (see _runs.write_config).
    """
    try:
        config = params.with_values(values).dump()
    except (TypeError, ValueError) as e:
        _log.warning(f"{path} is not written: {e}")
        return
    _runs.write_config(
        run, path, kind, cfg | dict(params=numutils.nativify(config)), root)
