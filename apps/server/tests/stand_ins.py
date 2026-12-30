"""
Stand-ins for what is slow or cannot be told when to end: what renders,
in the process of the tests, and what runs the fits and the
preparations, whose processes end when a test says so.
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

# The runs are read more often than people need
OFTEN = ServerLimits(run_read_every_seconds=0.01, run_look_every_seconds=0.05)


def said(message):
    """Return a message as the other side of a worker reads it."""
    return messages.read(io.BytesIO(b''.join(messages.encode(message))))


def render_context(workspace, driver, models=None):
    """
    The context of a render on a driver, with the models that are kept,
    if any; its stages are not heard.
    """
    return RenderContext(
        workspace, driver, lambda stage: None, models or KeptModels())


class RendersHere:
    """
    What renders for a server (see Renderer) in the process of the
    tests, on its processor, one render at a time: the worker of a pool
    takes seconds to start.
    """

    def __init__(self, root):
        self._workspace = Workspace(root)
        self._models = KeptModels()
        self._one = asyncio.Lock()

    async def render(self, task, gone=None):
        """Render, with what is said to and by a worker of the pool."""
        def work():
            with render_context(
                    self._workspace, PROCESSOR, self._models
            ) as context:
                return said(said(task).render(context))
        async with self._one:
            return await asyncio.to_thread(work)

    def running(self):
        """No render is announced."""
        return ()

    def stop(self, id_):
        """Every render has ended once it is answered."""

    def close_models(self):
        """Close the models that are kept."""
        self._models.close()

    async def release(self, unused):
        """There is no worker to end."""

    def close(self):
        """Every render ends by itself."""

    async def __aenter__(self):
        return self

    async def __aexit__(self, *error):
        """Close the models that are kept."""
        self._models.close()


class HeldProcess:
    """A process of a task that ends when it is interrupted."""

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
    """A process of a task that the system kills."""

    async def wait(self):
        return -signal.SIGKILL

    def output(self):
        return 'fitting'


class HeldExecutor:
    """An executor of one task at once, whose processes are held."""

    capacity = 1

    async def start(self, task, options, cwd):
        return HeldProcess()


class FitHere(HeldProcess):
    """
    The process of a fit whose run the test writes, and which ends as
    the test says, or when it is interrupted.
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
        """Write its manifest, as the task does once it has begun."""
        self._writer = write_fit(self._path, fitter) if self._task == 'fit' \
            else gbkfit.outputs.reopen(self._path)

    def end(self, state=None, status=0, words=''):
        """
        End it in a state of its manifest (None: without a word there),
        with a status, and what it says.
        """
        if self._writer is not None and state is None:
            change_process(self._path, id=ended_process())
        elif self._writer is not None:
            self._writer.close(state)
        self._status, self._words = status, words
        super().interrupt()

    def fail(self, error):
        """End it by an error, which its log has, with its traceback."""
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
    An executor of one fit at once, whose runs the test writes: the
    processes that it started, the last at the end.
    """
    capacity = 1

    def __init__(self):
        self.processes = []

    async def start(self, task, options, cwd):
        self.processes.append(FitHere(task, options))
        return self.processes[-1]


def write_fit(path, fitter='emcee'):
    """
    Begin the run of a fit in a folder, whose log of evaluations it can
    go on from; return its writer.
    """
    writer = gbkfit.outputs.create(str(path), 'fit', if_exists='overwrite')
    writer.write('config.yaml', 'config', dict(
        version=FORMAT_VERSION, root='../../..', fitter=dict(type=fitter)))
    evaluations = pathlib.Path(writer.filename('logs/evaluations.bin'))
    evaluations.touch()
    writer.record('logs/evaluations.bin', 'evaluations', 'bin')
    return writer


def change_process(path, **changes):
    """Change what the manifest of a run says of its process."""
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
