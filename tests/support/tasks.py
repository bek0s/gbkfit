"""
Tasks of gbkfit for the tests, as a user runs them, and configurations
paired with data for them.
"""

import json
import subprocess
import sys


def run_task(workdir, task, options, *flags):
    """
    Run a task of gbkfit (python -m gbkfit.tasks, with the given flags)
    in a directory, and return the finished process.
    """
    return subprocess.run(
        [sys.executable, '-m', 'gbkfit.tasks', *flags, task,
         json.dumps(options)],
        cwd=workdir, capture_output=True, text=True)


def data_grid(observation):
    """
    Remove the grid of an observation (its configuration), and return it
    as the options of data without world coordinates, which then give it
    (with the type of the data, that of the observation).
    """
    observation.pop('size')
    spectral = observation.pop('spectral')
    spectral.pop('size')
    return dict(
        type=observation['type'], step=observation.pop('step'),
        spectral=spectral)


def pair(config, dataset):
    """
    Pair the observation of a configuration with data (its section
    datasets).
    """
    config['datasets'] = [dataset]
