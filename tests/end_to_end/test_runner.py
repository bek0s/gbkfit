"""
Tests for the runner of the tasks (python -m gbkfit.tasks): it runs a
task with its options as JSON, and rejects the options that are not the
task's.
"""

import json
import os
import signal
import subprocess
import sys
import time

import pytest

from gbkfit.tasks import TASKS, prep
from gbkfit.tasks._runner import _exit_on_termination


def run_task(*args, stdin=None):
    """
    Run the runner with the given arguments, and a text on its stdin.
    """
    return subprocess.run(
        [sys.executable, '-m', 'gbkfit.tasks', *args],
        capture_output=True, text=True, input=stdin)


def test_a_task_runs_with_its_options():
    options = dict(output_dir='tables', if_exists='fail')
    result = run_task('prep_lsf_muse', json.dumps(options))
    assert result.returncode == 0, result.stderr
    assert os.path.isfile('tables/prep_lsf.ecsv')


def test_a_task_reads_long_options_from_stdin():
    # Longer than an argument of a command line can be: an error of the
    # task, which has read them
    options = dict(output_dir='tables', directory='x' * 200_000)
    result = run_task('prep_lsf_muse', '-', stdin=json.dumps(options))
    assert result.returncode == 1
    assert "unexpected keyword argument 'directory'" in result.stderr
    result = run_task(
        'prep_lsf_muse', '-', stdin=json.dumps(dict(output_dir='tables')))
    assert result.returncode == 0, result.stderr


def test_what_a_task_returns_is_written_as_json():
    result = run_task(
        '--result', 'result.json', 'prep_lsf_muse',
        json.dumps(dict(output_dir='tables')))
    assert result.returncode == 0, result.stderr
    with open('result.json', encoding='utf-8') as f:
        assert json.load(f) == os.path.abspath('tables/prep_lsf.ecsv')


@pytest.mark.parametrize('args, status, message', [
    # Options that are not the task's are an error of the user's input,
    # as one of a configuration; an invalid command line is argparse's
    (['prep_lsf_muse', '{"directory": "x"}'], 1,
     "unexpected keyword argument 'directory'"),
    (['eval', '{}'], 1, "missing a required argument: 'mode'"),
    (['prep_lsf_muse', '[]'], 2, "must be a JSON object"),
    (['evaluate'], 2, "invalid choice: 'evaluate'")])
def test_invalid_tasks_and_options_are_rejected(args, status, message):
    result = run_task(*args)
    assert result.returncode == status and message in result.stderr


def test_every_prep_task_is_a_task():
    # Prep exports more than tasks, e.g. PreparedFiles
    assert {name for name in TASKS if name.startswith('prep_')} == {
        name for name in prep.__all__ if name.startswith('prep_')}


@pytest.mark.skipif(not hasattr(signal, 'SIGHUP'), reason="POSIX signals")
@pytest.mark.parametrize('signum', [signal.SIGTERM, signal.SIGHUP])
def test_a_request_to_end_the_process_exits_as_ctrl_c_does(signum):
    # A run it leaves is then interrupted (see gbkfit.outputs.RunWriter)
    with pytest.raises(SystemExit) as raised:
        with _exit_on_termination():
            os.kill(os.getpid(), signum)
            time.sleep(5)
    assert raised.value.code == 128 + signum
    assert signal.getsignal(signum) is signal.SIG_DFL
