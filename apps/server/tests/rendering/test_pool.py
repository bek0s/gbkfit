"""
The pool renders in worker processes (see RenderPool). It announces a
long render, which can then be stopped. It drops a waiting render whose
client has gone. An error in a render does not harm the worker. A worker
without work is ended. Some renders run on a graphics card.
"""

import asyncio
import concurrent.futures
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from gbkfit_server.api import create_app
from gbkfit_server.describe.devices import find_devices
from gbkfit_server.drawing.maps import GalaxyMapsRequest, maps_task
from gbkfit_server.errors import Cancelled, Failed, Invalid
from gbkfit_server.evaluation.subjects import evaluation_task
from gbkfit_server.events import Events
from gbkfit_server.limits import ServerLimits
from gbkfit_server.rendering.pool import RenderPool
from gbkfit_server.rendering.task import RenderTask
from gbkfit_server.rendering.worker import start_worker
from gbkfit_server.server import Server
from gbkfit_server.tasks.executor import LocalExecutor
from gbkfit_server.workspace.subjects import GalaxyAlone
from gbkfit_server.workspace.workspace import Workspace

from answers import read_arrays
from slow_galaxy import SLOW, SLOW_VALUES
from stand_ins import PROCESSOR, render_context
from waiting import until


# A thin gas disk, which renders very quickly
DISK = dict(components=[dict(
    type='line_thin_disk', loose=False, tilted=False,
    rnodes=list(range(0, 11, 2)), rptraits=dict(type='exponential'),
    vptraits=dict(type='arctan', direction='tan'),
    dptraits=dict(type='uniform'))])
DISK_VALUES = dict(
    xpos=0, ypos=0, posa=30, incl=60, vsys=0, rpt_a=1, rpt_s=3, vpt_rt=2,
    vpt_vt=150, dpt_a=20)


class Worker:
    """A worker of a pool that counts its renders."""

    def __init__(self, process):
        self._process = process
        self.asked = 0

    async def ask(self, request, tell):
        self.asked += 1
        return await self._process.ask(request, tell)

    def __getattr__(self, name):
        return getattr(self._process, name)


class Workers:
    """
    Starts the workers of a workspace for a pool, and records them.
    """

    def __init__(self, root):
        self._root = root
        self.started = []

    async def start(self):
        self.started.append(Worker(await start_worker(self._root)))
        return self.started[-1]


@pytest.fixture
def workers(root):
    return Workers(root)


def maps_of(galaxy, values, title=None):
    """Return the task that renders the maps of a galaxy."""
    return maps_task(GalaxyMapsRequest(
        project='study', content=galaxy, values=values, title=title))


def test_a_long_render_is_announced_and_can_be_stopped(workers):
    async def main():
        events = Events()
        seen = []

        async def listen():
            with events.subscribed() as published:
                async for event in published:
                    seen.append(event.render)
        listener = asyncio.create_task(listen())
        async with RenderPool(
                workers.start, events,
                limits=ServerLimits(renders=1, quick_seconds=0.2)) as pool:
            slow = asyncio.create_task(pool.render(
                maps_of(SLOW, SLOW_VALUES, 'slow')))
            # The announced render is already running, and does not wait
            # for its worker to start
            await until(lambda: any(
                render.stage == 'evaluating' for render in pool.running()))
            render, = pool.running()
            assert render.title == 'galaxy slow, sky'
            pool.stop(render.id)
            with pytest.raises(Cancelled):
                await slow
            assert pool.running() == ()
            # Stopping the render ended its worker, so another worker
            # does the next render
            result = await pool.render(
                maps_of(DISK, DISK_VALUES, 'disk'))
            assert 'surface_brightness' in result[1]
        listener.cancel()
        seen = [told for told in seen if told.id == render.id]
        assert (seen[0].state, seen[-1].state) == ('running', 'cancelled')
        orders = [told.order for told in seen]
        assert orders == sorted(set(orders))
    asyncio.run(main())


def test_a_waiting_render_is_dropped_when_its_client_goes(workers):
    async def main():
        async with RenderPool(
                workers.start, Events(),
                limits=ServerLimits(renders=1, quick_seconds=60)) as pool:
            slow = asyncio.create_task(pool.render(
                maps_of(SLOW, SLOW_VALUES, 'slow')))
            await asyncio.sleep(0.5)

            async def gone():
                """Return at once, like a client that has gone away."""
            # The only worker is busy with the slow render, so this
            # render waits
            with pytest.raises(Cancelled):
                await pool.render(maps_of(DISK, DISK_VALUES, 'disk'), gone)
            assert not slow.done()
            slow.cancel()
    asyncio.run(main())


def test_a_render_that_goes_on_without_its_client_is_stopped(workers):
    # A client can go away before its render has become a long one. A
    # quick render then still ends by itself.
    async def main():
        async with RenderPool(
                workers.start, Events(),
                limits=ServerLimits(renders=1, quick_seconds=0.5)) as pool:
            await pool.render(maps_of(DISK, DISK_VALUES, 'disk'))
            worker, = workers.started

            async def render(task):
                """
                Render for a client that goes away once the worker has
                the task.
                """
                before = worker.asked

                async def gone():
                    while worker.asked == before:
                        await asyncio.sleep(0)
                await pool.render(task, gone)
            with pytest.raises(Cancelled):
                await render(maps_of(DISK, DISK_VALUES, 'disk'))
            await asyncio.sleep(1)
            assert not worker.has_ended
            with pytest.raises(Cancelled):
                await render(maps_of(SLOW, SLOW_VALUES))
            assert not worker.has_ended
            await until(lambda: worker.has_ended)
    asyncio.run(main())


def test_the_errors_of_a_render_are_its_own(workers):
    async def main():
        async with RenderPool(workers.start, Events()) as pool:
            with pytest.raises(Invalid, match="component"):
                await pool.render(maps_of(dict(components=[]), {}))
            # The worker still works after the error
            result = await pool.render(
                maps_of(DISK, DISK_VALUES, 'disk'))
            assert 'surface_brightness' in result[1]
    asyncio.run(main())


def test_a_mistake_of_the_code_in_a_render_is_logged(workers, caplog):
    async def main():
        async with RenderPool(workers.start, Events()) as pool:
            with pytest.raises(Failed, match='RenderContext'):
                await pool.render(RenderTask('broken', len))
    asyncio.run(main())
    assert 'Traceback' in caplog.text and 'RenderContext' in caplog.text


def test_a_client_renders_and_stops_it(root, token):
    # The requests go over HTTP to a server that renders in real worker
    # processes
    def view(galaxy, values):
        return client.post('/api/v1/renders/galaxy-maps', json=dict(
            project='study', content=galaxy, values=values))

    server = Server(root, LocalExecutor())
    app = create_app(server, token, {})
    with TestClient(app, headers=dict(authorization=f'Bearer {token}')) \
            as client, concurrent.futures.ThreadPoolExecutor() as threads:
        slow = threads.submit(view, SLOW, SLOW_VALUES)
        while not (running := server.renders.running()):
            assert not slow.done()
            time.sleep(0.05)
        [render] = running
        assert client.post(
            f'/api/v1/renders/{render.id}/stop').status_code == 204
        assert slow.result().status_code == 409
        # Stopping a render that has ended is not an error
        assert client.post(
            f'/api/v1/renders/{render.id}/stop').status_code == 204
        response = view(DISK, DISK_VALUES)
        assert 'surface_brightness' in read_arrays(response)[1]


@pytest.fixture
def card():
    """The driver of a graphics card."""
    cards = [
        device.driver for device in find_devices()
        if device.driver.type == 'cuda']
    if not cards:
        pytest.skip("no CUDA GPU")
    return cards[0]


@pytest.fixture
def on_processor(root):
    """The context of a render on the processor."""
    return render_context(Workspace(root), PROCESSOR)


@pytest.mark.cuda
def test_the_maps_of_a_card_are_those_of_the_processor(
        root, card, on_processor):
    on_card = render_context(Workspace(root), card)
    maps, expected = (
        maps_of(DISK, DISK_VALUES).render(context)[1]
        for context in (on_card, on_processor))
    assert maps.keys() == expected.keys()
    for name, values in maps.items():
        np.testing.assert_allclose(
            values, expected[name], rtol=1e-3, atol=1e-3, err_msg=name)


@pytest.mark.cuda
def test_a_worker_evaluates_a_cube_on_a_card(workers, card, on_processor):
    task = evaluation_task(GalaxyAlone(
        project='study', content=DISK, values=DISK_VALUES))

    async def main():
        async with RenderPool(workers.start, Events(), lambda: card) as pool:
            return await pool.render(task)
    cube, expected = (
        evaluated.items['spectra']['model'].array
        for evaluated in (asyncio.run(main()), task.render(on_processor)))
    np.testing.assert_allclose(cube, expected, atol=1e-3 * expected.max())


def test_a_worker_that_renders_nothing_is_ended(workers):
    async def main():
        async with RenderPool(
                workers.start, Events(),
                limits=ServerLimits(renders=1)) as pool:
            async def render():
                disk = await pool.render(
                    maps_of(DISK, DISK_VALUES, 'disk'))
                return workers.started[-1], disk[1]['surface_brightness']
            first, light = await render()
            await pool.release(60)
            assert not first.has_ended
            await pool.release(0)
            assert first.has_ended
            # Another worker starts for the next render. A worker is not
            # ended while it renders.
            rendering = asyncio.create_task(render())
            while not rendering.done():
                await pool.release(0)
                await asyncio.sleep(0.01)
            second, again = await rendering
            assert second is not first and not second.has_ended
            assert again.shape == light.shape
    asyncio.run(main())
