"""Python modules that run in their own process."""

import asyncio
import os
import signal
import subprocess
import sys
import time

import pytest

from gbkfit_server.processes.module import ModuleProcess


# This module writes to its log until it is interrupted. Then it writes
# the best result so far.
FIT = '''
import pathlib, sys, time

try:
    for step in range(10_000):
        print("step", step, file=sys.stderr, flush=True)
        if step == 20:
            pathlib.Path('started').touch()
        time.sleep(0.001)
except KeyboardInterrupt:
    print("stopped", file=sys.stderr, flush=True)
    pathlib.Path('best').write_text(str(step))
'''

# This server starts the module, prints the id of the process, and waits
SERVER = '''
import asyncio
from gbkfit_server.processes.module import ModuleProcess

async def main():
    process = await ModuleProcess.start('fit', cwd='.')
    print(process.pid, flush=True)
    await process.wait()

asyncio.run(main())
'''


@pytest.fixture
def folder(tmp_path):
    """A folder with the module."""
    (tmp_path / 'fit.py').write_text(FIT, encoding='utf-8')
    return tmp_path


def wait_for(file):
    """Wait until a file exists."""
    for _ in range(600):
        if file.exists():
            return
        time.sleep(0.05)
    raise TimeoutError(f"{file} is not there")


def test_a_process_has_the_end_of_its_log(folder):
    async def main():
        process = await ModuleProcess.start('fit', cwd=str(folder))
        await asyncio.to_thread(wait_for, folder / 'started')
        going = process.log()
        process.interrupt()
        assert await process.wait() == 0
        return going, process.log()

    going, ended = asyncio.run(main())
    assert going.startswith('step 0\n')
    lines = ended.splitlines()
    assert lines[-1] == 'stopped' and len(lines) <= 200
    # The log is read while the process writes to it. No line may be
    # lost or overwritten.
    steps = [int(line.removeprefix('step ')) for line in lines[:-1]]
    assert steps == list(range(steps[0], steps[-1] + 1))


def test_a_process_goes_on_without_the_server_that_started_it(folder):
    with subprocess.Popen(
            [sys.executable, '-c', SERVER], cwd=folder,
            stdout=subprocess.PIPE) as server:
        assert server.stdout is not None
        process = int(server.stdout.readline())
        wait_for(folder / 'started')
        server.kill()
    # The process still writes to its log
    time.sleep(0.2)
    os.kill(process, signal.SIGINT)
    wait_for(folder / 'best')
