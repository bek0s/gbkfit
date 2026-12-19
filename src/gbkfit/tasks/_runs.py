"""
Helpers shared by the tasks: the directory of a run, its log, and the
configurations written into it (gbkfit.setup sets configurations up, and
gbkfit.outputs writes the outputs of evaluations).
"""

import contextlib
import copy
import logging
import os
import sys
from collections.abc import Generator, Mapping
from typing import Any

from gbkfit.config import FORMAT_VERSION
import gbkfit.outputs
from gbkfit.setup import ConfigFile


# The log of a run, and the form of its messages
_LOG = 'logs/gbkfit.log'
_LOG_FORMAT = (
    '{asctime}:{processName}({process}):{threadName}({thread}):'
    '{levelname}:{name}:{funcName}:{lineno}:{message}')


def run_dir(
        output_dir: str | None,
        if_exists: gbkfit.outputs.IfExists,
        config: ConfigFile
) -> tuple[str, gbkfit.outputs.IfExists]:
    """
    Return the directory of the run of a configuration, and what to do
    if it exists: the one given, or by default the next run of its setup
    in its project, made now (runs/<setup>/<n>; see
    gbkfit.project.Project.make_run_directory) and so written into, or
    else 'output'.
    """
    if output_dir is not None:
        return output_dir, if_exists
    if config.setup is not None:
        return config.project.make_run_directory(config.setup), 'overwrite'
    return 'output', if_exists


def write_setup(run: gbkfit.outputs.RunWriter, config: ConfigFile) -> None:
    """
    Write the sources of a configuration in a project as a product of a
    run (setup.json, kind 'setup'; see gbkfit.project.Sources), with
    the folder of the project relative to the run ('project').
    """
    if config.project is None:
        return
    run.write(
        'setup.json', 'setup',
        dict(project=os.path.relpath(config.project.path, run.path))
        | config.sources.to_dict())


@contextlib.contextmanager
def run_log(run: gbkfit.outputs.RunWriter) -> Generator[None]:
    """
    While the block runs, copy the log of GBKFIT (the logger 'gbkfit',
    at its level) to the log of a run (logs/gbkfit.log, kind 'log';
    appended to, e.g. when a fit resumes), with the time, the process,
    the thread and the place of each message; and the error that ends
    the block, if any, with its traceback, to that log alone (the
    program that runs the task shows it as it chooses).
    """
    handler = logging.FileHandler(run.filename(_LOG), encoding='utf-8')
    handler.setFormatter(logging.Formatter(_LOG_FORMAT, style='{'))
    run.record(_LOG, 'log', 'log')
    logger = logging.getLogger('gbkfit')
    logger.addHandler(handler)
    try:
        yield
    except Exception:
        handler.handle(logger.makeRecord(
            logger.name, logging.ERROR, __file__, 0, "the run failed", None,
            sys.exc_info(), func='run_log'))
        raise
    finally:
        logger.removeHandler(handler)
        handler.close()


def write_config(
        run: gbkfit.outputs.RunWriter,
        path: str,
        kind: str,
        cfg: Mapping[str, Any],
        root: str,
        **ids: str
) -> None:
    """
    Write a configuration as a product of a run (YAML), with the version
    of its format and its root (the directory its relative paths are
    relative to) relative to the directory of its file.
    """
    directory = os.path.dirname(os.path.join(run.path, path))
    run.write(
        path, kind,
        dict(version=FORMAT_VERSION,
             root=os.path.relpath(root, directory)) | copy.deepcopy(cfg),
        **ids)
