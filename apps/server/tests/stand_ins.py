"""
Replacements for the slow parts of the server. RendersHere renders in
the process of the tests. The executors run no processes, and a test
decides when their fits and preparations end.
"""

import asyncio
import io
import json
import pathlib
import signal
import subprocess
import sys

import gbkfit.outputs
from gbkfit.config import FORMAT_VERSION
from gbkfit_server.limits import ServerLimits
from gbkfit_server.model import ProcessorDriver
from gbkfit_server.processes import messages
from gbkfit_server.rendering.context import RenderContext
from gbkfit_server.rendering.kept import KeptModels
from gbkfit_server.workspace.workspace import Workspace


PROCESSOR = ProcessorDriver(type='host')

# The server reads the runs very often, so that the tests are fast
OFTEN = ServerLimits(run_read_every_seconds=0.01, run_look_every_seconds=0.05)


def said(message):
    """
    Return a message as the other side of the pipe to a worker reads it.
    """
    return messages.read(io.BytesIO(b''.join(messages.encode(message))))


def render_context(workspace, driver, models=None):
    """
    Return the context of a render on a driver. Without `models` no
    model is loaded yet. The stages of the render are ignored.
    """
    return RenderContext(
        workspace, driver, lambda stage: None, models or KeptModels())


class RendersHere:
    """
    A renderer (see Renderer) that renders in the process of the tests,
    on the processor, one render at a time. A worker of the real pool
    takes seconds to start.
    """

    def __init__(self, root):
        self._workspace = Workspace(root)
        self._models = KeptModels()
        self._one = asyncio.Lock()

    async def render(self, task, gone=None):
        """
        Render a task. The task and its result are encoded and decoded,
        as they are for a worker.
        """
        def work():
            with render_context(
                    self._workspace, PROCESSOR, self._models
            ) as context:
                return said(said(task).render(context))
        async with self._one:
            return await asyncio.to_thread(work)

    def running(self):
        """Return no renders: they are not announced."""
        return ()

    def stop(self, id_):
        """Do nothing: a render cannot be stopped."""

    def close_models(self):
        """Close the loaded models."""
        self._models.close()

    async def release(self, unused):
        """Do nothing: there is no worker to end."""

    def close(self):
        """Do nothing: every render ends by itself."""

    async def __aenter__(self):
        return self

    async def __aexit__(self, *error):
        """Close the loaded models."""
        self._models.close()


class HeldProcess:
    """The process of a task, which ends when it is interrupted."""

    def __init__(self):
        self._ended = asyncio.Event()

    async def wait(self):
        await self._ended.wait()
        return 0

    def interrupt(self):
        self._ended.set()

    def output(self):
        return ''

    def result(self):
        return None


class KilledProcess(HeldProcess):
    """The process of a task that the system kills."""

    async def wait(self):
        return -signal.SIGKILL

    def output(self):
        return 'fitting'


class HeldExecutor:
    """
    An executor of one task at a time. Its processes end when
    interrupted.
    """

    capacity = 1

    async def start(self, task, options, cwd):
        return HeldProcess()


class FitHere(HeldProcess):
    """
    The process of a fit. The test writes the run and ends the process.
    The process also ends when it is interrupted.
    """

    def __init__(self, task, options):
        super().__init__()
        self.options = options
        self._task = task
        self._path = options['output_dir']
        self._writer = None
        self._status = 0
        self._words = ''

    def write(self, fitter='emcee'):
        """
        Write the manifest of the run, as a task does when it begins.
        """
        self._writer = write_fit(self._path, fitter) if self._task == 'fit' \
            else gbkfit.outputs.reopen(self._path)

    def end(self, state=None, status=0, words=''):
        """
        End the process.

        Parameters
        ----------
        state
            The state in the manifest. None leaves the manifest without
            an end, as a crash does.
        status
            The exit status of the process.
        words
            The output of the process.
        """
        if self._writer is not None and state is None:
            change_process(self._path, id=ended_process())
        elif self._writer is not None:
            self._writer.close(state)
        self._status, self._words = status, words
        super().interrupt()

    def fail(self, error):
        """
        End the process with an error, and write its traceback to the
        log.
        """
        log = pathlib.Path(self._writer.filename('logs/gbkfit.log'))
        log.write_text(
            'Traceback (most recent call last):\n'
            f'  File "fit.py", line 1, in fit\n{error}\n', encoding='utf-8')
        self._writer.record('logs/gbkfit.log', 'log', 'log')
        self.end('failed', status=1, words='it ended')

    def interrupt(self):
        self.end('interrupted', status=130)

    async def wait(self):
        await super().wait()
        return self._status

    def output(self):
        return self._words


class FitsHere:
    """
    An executor of one fit at a time, which starts processes of FitHere.
    `processes` has them in the order in which they started.
    """
    capacity = 1

    def __init__(self):
        self.processes = []

    async def start(self, task, options, cwd):
        self.processes.append(FitHere(task, options))
        return self.processes[-1]


def write_fit(path, fitter='emcee'):
    """
    Begin the run of a fit in a folder, and return its writer. The run
    has a log of evaluations, so that it can be resumed.
    """
    writer = gbkfit.outputs.create(str(path), 'fit', if_exists='overwrite')
    writer.write('config.yaml', 'config', dict(
        version=FORMAT_VERSION, root='../../..', fitter=dict(type=fitter)))
    evaluations = pathlib.Path(writer.filename('logs/evaluations.bin'))
    evaluations.touch()
    writer.record('logs/evaluations.bin', 'evaluations', 'bin')
    return writer


def change_process(path, **changes):
    """Change entries of the process in the manifest of a run."""
    manifest = pathlib.Path(path, gbkfit.outputs.MANIFEST)
    content = json.loads(manifest.read_text(encoding='utf-8'))
    content['process'].update(changes)
    manifest.write_text(json.dumps(content), encoding='utf-8')


def ended_process():
    """Return the id of a process that has ended."""
    with subprocess.Popen([sys.executable, '-c', '']) as process:
        return process.pid


class StartingExecutor(HeldExecutor):
    """An executor whose processes take a moment to start."""

    async def start(self, task, options, cwd):
        await asyncio.sleep(0.05)
        return await super().start(task, options, cwd)
