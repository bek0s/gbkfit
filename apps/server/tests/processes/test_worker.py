"""Workers: what is asked of them, and what they answer."""

import asyncio

import pytest

from gbkfit_server.errors import Failed, Invalid, WrongState
from gbkfit_server.processes.worker import WorkerEnded, WorkerProcess


# A worker that prints, as a library may, and does what it is asked
WORKER = '''
import os, sys
from gbkfit_server.processes.worker import WorkerChannel

channel = WorkerChannel()
print("a word of an import")
from gbkfit_server.errors import Invalid, WrongState

class Refused(Invalid):
    pass

def work(request):
    channel.tell('working')
    print("a word of the work", file=sys.stderr, flush=True)
    if request == 'refuse':
        raise Refused("not this")
    if request == 'forbid':
        raise WrongState("not now")
    if request == 'break':
        raise TypeError("a mistake of the code")
    if request == 'end':
        os._exit(3)
    return request * 2

for request in channel.requests():
    channel.answer(lambda: work(request))
'''


@pytest.fixture
def folder(tmp_path):
    """A folder with the module of the worker."""
    (tmp_path / 'doubles.py').write_text(WORKER, encoding='utf-8')
    return str(tmp_path)


def test_a_worker_answers_one_request_after_another(folder, caplog):
    async def main():
        worker = await WorkerProcess.start('doubles', cwd=folder)
        stages = []
        assert await worker.ask([1, 2], stages.append) == [1, 2, 1, 2]
        with pytest.raises(Invalid, match='not this') as refusal:
            await worker.ask('refuse', stages.append)
        assert refusal.type is Invalid
        with pytest.raises(WrongState, match='not now'):
            await worker.ask('forbid', stages.append)
        with pytest.raises(Failed, match='a mistake of the code'):
            await worker.ask('break', stages.append)
        assert await worker.ask('a', stages.append) == 'aa'
        assert stages == ['working'] * 5
        with pytest.raises(WorkerEnded, match='a word of the work'):
            await worker.ask('end', stages.append)
        assert worker.has_ended
        with pytest.raises(WorkerEnded):
            await worker.ask('a', stages.append)

    asyncio.run(main())
    assert 'Traceback' in caplog.text


def test_a_worker_that_cannot_start_says_why(folder):
    with pytest.raises(WorkerEnded, match='No module named'):
        asyncio.run(WorkerProcess.start('nothing', cwd=folder))
