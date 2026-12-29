"""How runs are started, wait for their turn, and end."""

import asyncio
import pathlib
import shutil

import pytest

import gbkfit.outputs
from gbkfit_server.errors import InUse, Invalid, NotFound
from gbkfit_server.runs import known
from gbkfit_server.runs.executor import LocalExecutor
from gbkfit_server.runs.models import StartRun
from gbkfit_server.server import Server
from gbkfit_server.workspace.pieces import delete_piece
from gbkfit_server.workspace.revisions import ANY

from stand_ins import FitsHere, RendersHere, StartingExecutor, write_fit
from waiting import until


FIRST = 'study/runs/disk/1'
SECOND = 'study/runs/disk/2'


@pytest.fixture(autouse=True)
def often(monkeypatch):
    """The runs are read more often than people need."""
    monkeypatch.setattr(known, '_READ', 0.01)


@pytest.fixture
def fits():
    """An executor of fits whose runs the test writes."""
    return FitsHere()


def asked(name, setup='disk'):
    """The request of a run, by its name."""
    return StartRun(request_id=name, project='study', setup=setup)


async def states(server):
    """The states of the runs of the project, by their folders."""
    return {
        run.run: run.state for run in (await server.runs.of('study')).runs}


async def reach(server, expected):
    """Wait until the runs of the project are in these states."""
    for _ in range(500):
        if (now := await states(server)) == expected:
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"they are {now}, not {expected}")


def test_a_setup_is_run_into_its_runs(root):
    # By the library, in a process of its own; its setup has no data
    async def main():
        server = Server(root, LocalExecutor())
        async with server.running():
            run = await server.control.start(asked('one'))
            assert (run.run, run.number) == (FIRST, 1)
            assert run.state in ('queued', 'starting')
            assert pathlib.Path(root, FIRST).is_dir()
            await until(lambda: not server.runs.launched())
            [run] = (await server.runs.of('study')).runs
        return run

    run = asyncio.run(main())
    assert run.state == 'failed'
    assert run.problem == "a fit needs the section 'fitter'"


def test_the_runs_run_in_the_order_they_were_asked_for(root, fits):
    async def main():
        server = Server(root, fits)
        async with server.running():
            for name in ('one', 'two', 'three'):
                await server.control.start(asked(name))
            third = 'study/runs/disk/3'
            await reach(server, {
                FIRST: 'starting', SECOND: 'queued', third: 'queued'})
            fits.processes[0].write()
            await reach(server, {
                FIRST: 'running', SECOND: 'queued', third: 'queued'})
            fits.processes[0].end('complete')
            await reach(server, {
                FIRST: 'complete', SECOND: 'starting', third: 'queued'})
            # One that waits leaves its place to the next
            await server.control.stop(third)
            await server.control.start(asked('four'))
            await server.control.stop(SECOND)
            await reach(server, {FIRST: 'complete', third: 'starting'})
            assert len(fits.processes) == 3
    asyncio.run(main())


def test_the_models_kept_make_room_for_a_run_that_starts(root, fits):
    closed = []

    class Renders(RendersHere):
        def close_models(self):
            closed.append(len(fits.processes))

    async def main():
        server = Server(root, fits, renders=Renders(root))
        async with server.running():
            for name in ('one', 'two'):
                await server.control.start(asked(name))
            await reach(server, {FIRST: 'starting', SECOND: 'queued'})
            # Before its process, and not before its turn
            assert closed == [0]
            fits.processes[0].write()
            fits.processes[0].end('complete')
            await reach(server, {FIRST: 'complete', SECOND: 'starting'})
            assert closed == [0, 1]
    asyncio.run(main())


def test_a_run_asked_for_twice_is_run_once(root, fits):
    async def main():
        server = Server(root, fits)
        async with server.running():
            # Also before the first is answered
            one, again = await asyncio.gather(
                server.control.start(asked('one')),
                server.control.start(asked('one')))
            other = await server.control.start(asked('other'))
            # Of another setup it is a mistake of the client
            with pytest.raises(Invalid, match="had the request_id 'one'"):
                await server.control.start(asked('one', 'new'))
            # One that was refused can be asked for again
            with pytest.raises(NotFound, match="no setup 'new'"):
                await server.control.start(asked('new', 'new'))
            shutil.copy(
                pathlib.Path(root, 'study/setups/disk.yaml'),
                pathlib.Path(root, 'study/setups/new.yaml'))
            new = await server.control.start(asked('new', 'new'))
        return one.run, again.run, other.run, new.run

    assert asyncio.run(main()) == (
        FIRST, FIRST, SECOND, 'study/runs/new/1')


def test_a_run_that_could_not_start_can_be_asked_for_again(
        root, fits, monkeypatch):
    # Also if that was no mistake of the client
    def fails(setup):
        raise KeyError('nothing')

    async def main():
        server = Server(root, fits)
        async with server.running():
            with monkeypatch.context() as broken:
                broken.setattr('gbkfit.setup.config_texts', fails)
                with pytest.raises(KeyError):
                    await server.control.start(asked('one'))
            return (await server.control.start(asked('one'))).run

    assert asyncio.run(main()) == FIRST


def test_a_run_is_of_its_setup_as_it_was_asked_for(root, fits):
    setup = pathlib.Path(root, 'study/setups/disk.yaml')

    async def main():
        server = Server(root, fits)
        async with server.running():
            before = setup.read_text(encoding='utf-8')
            await server.control.start(asked('one'))
            await until(lambda: fits.processes)
            setup.write_text('galaxies: [other]\n', encoding='utf-8')
            return before, fits.processes[0].options

    before, options = asyncio.run(main())
    assert options['texts'][str(setup)] == before
    assert options['output_dir'] == str(pathlib.Path(root, FIRST))


def test_a_setup_that_cannot_be_read_is_not_run(root, fits):
    pathlib.Path(root, 'study/setups/disk.yaml').write_text(
        'galaxies: [', encoding='utf-8')

    async def main():
        server = Server(root, fits)
        async with server.running():
            with pytest.raises(Invalid, match='disk.yaml'):
                await server.control.start(asked('one'))
            return await states(server)

    assert asyncio.run(main()) == {}


def test_a_server_that_closes_stops_its_runs(root, fits):
    paused = pathlib.Path(root, 'study/runs/old/1')
    write_fit(paused).close('interrupted')
    (paused / 'paused').touch()

    async def main():
        server = Server(root, fits)
        async with server.running():
            await server.control.start(asked('one'))
            await until(lambda: fits.processes)
            fits.processes[0].write()
            await server.control.start(asked('two'))
            await server.control.resume('study/runs/old/1')
            await reach(server, {
                FIRST: 'running', SECOND: 'queued',
                'study/runs/old/1': 'queued'})
        # As another server finds them
        return await states(Server(root, fits))

    assert asyncio.run(main()) == {
        FIRST: 'stopped', 'study/runs/old/1': 'paused'}


def test_a_run_that_starts_as_the_server_closes_is_gone(root):
    async def main():
        server = Server(root, StartingExecutor())
        async with asyncio.timeout(5), server.running():
            await server.control.start(asked('one'))
            await asyncio.sleep(0.01)
        return await states(server)

    assert asyncio.run(main()) == {}


def test_a_fit_says_why_it_failed(root, fits):
    async def main():
        server = Server(root, fits)
        ends = [
            # Killed, with a manifest that says it is running; before it
            # has one, in the words of its process; and by an error of
            # its log, whatever its process says
            lambda fit: fit.end(status=-9),
            lambda fit: fit.end(status=1, words='reading\nerror: no data\n'),
            lambda fit: fit.fail('KeyError: 1')]
        async with server.running():
            for name, end in enumerate(ends):
                await server.control.start(asked(str(name)))
                await until(lambda count=name: len(fits.processes) > count)
                if name != 1:
                    fits.processes[-1].write()
                end(fits.processes[-1])
                await until(lambda: not server.runs.launched())
            return [
                run.problem for run in (await server.runs.of('study')).runs]

    assert asyncio.run(main()) == [
        "killed by the system (SIGKILL): most often, out of memory",
        "no data", "KeyError: 1"]


def test_a_mistake_of_the_code_in_a_run_is_logged(root, caplog):
    class Broken:
        capacity = 1

        async def start(self, task, options, cwd):
            raise KeyError('nothing')

    async def main():
        server = Server(root, Broken())
        async with server.running():
            await server.control.start(asked('one'))
            await reach(server, {FIRST: 'failed'})
            [run] = (await server.runs.of('study')).runs
        return run.problem

    assert 'nothing' in asyncio.run(main())
    assert 'Traceback' in caplog.text


def test_a_setup_is_kept_while_a_run_of_it_waits(root, fits):
    async def main():
        server = Server(root, fits)
        write_fit(pathlib.Path(root, FIRST)).close('interrupted')
        async with server.running():
            # Also one that is to go on
            await server.control.start(asked('one'))
            await server.control.resume(FIRST)
            for path in (
                    'study', 'study/setups/disk.yaml', FIRST, SECOND):
                assert server.runs.busy(path)
            for path in ('study/setups/other.yaml', 'study/runs/disk/11'):
                assert not server.runs.busy(path)
            with pytest.raises(InUse, match='disk #2 is waiting or running'):
                await server.control.delete(SECOND)
    asyncio.run(main())


def test_the_name_of_a_run_deleted_is_used_again(root, fits):
    async def main():
        server = Server(root, fits)
        async with server.running():
            first = await server.control.start(asked('one'))
            await server.control.stop(FIRST)
            # Stopped before it wrote anything: its number is free
            await until(lambda: not server.runs.launched())
            second = await server.control.start(asked('two'))
            await until(lambda: len(fits.processes) == 2)
            fits.processes[-1].write()
            await reach(server, {FIRST: 'running'})
            with pytest.raises(NotFound, match='no run 1 of disk'):
                await server.control.start(asked('one'))
            return first, second

    first, second = asyncio.run(main())
    assert first.run == second.run and first.order < second.order


def test_a_deleted_setup_leaves_runs_that_go_on(root, fits):
    write_fit(pathlib.Path(root, FIRST)).close('interrupted')

    async def main():
        server = Server(root, fits)
        async with server.running():
            delete_piece(
                server.workspace, 'study', 'setups', 'disk', ANY)
            await server.control.resume(FIRST)
            await until(lambda: fits.processes)
            fits.processes[0].write()
            await reach(server, {FIRST: 'running'})
            fits.processes[0].end('complete')
            await reach(server, {FIRST: 'complete'})
        return gbkfit.outputs.open(str(pathlib.Path(root, FIRST))).state

    assert asyncio.run(main()) == 'complete'
