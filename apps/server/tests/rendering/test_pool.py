"""
The renders of the server in their worker processes (see RenderPool): a
long render is announced and can be stopped, a waiting one is dropped
when its client goes, the errors of a render are those of the render,
and a worker that renders nothing is ended; and those on a graphics
card.
"""

import asyncio
import concurrent.futures
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from gbkfit_server.api import create_app
from gbkfit_server.describe.devices import find_devices
from gbkfit_server.errors import Cancelled, Failed, Invalid
from gbkfit_server.events import Events
from gbkfit_server.rendering.maps import GalaxyMapsRequest, draw_maps
from gbkfit_server.rendering.pool import RenderPool
from gbkfit_server.rendering.request import RenderTask
from gbkfit_server.rendering.subject_requests import SubjectRequest
from gbkfit_server.runs.executor import LocalExecutor
from gbkfit_server.server import Server
from gbkfit_server.workspace.subjects import GalaxyAlone
from gbkfit_server.workspace.workspace import Workspace

from answers import read_arrays
from stand_ins import render_context
from waiting import until


# A thin gas disk, which renders at once, and a thick disk of many
# clouds, which renders for seconds or more
DISK = dict(components=[dict(
    type='line_thin_disk', loose=False, tilted=False,
    rnodes=list(range(0, 11, 2)), rptraits=dict(type='exponential'),
    vptraits=dict(type='arctan', direction='tan'),
    dptraits=dict(type='uniform'))])
DISK_VALUES = dict(
    xpos=0, ypos=0, posa=30, incl=60, vsys=0, rpt_a=1, rpt_s=3, vpt_rt=2,
    vpt_vt=150, dpt_a=20)
SLOW = dict(components=[dict(
    type='line_thick_disk', loose=False, tilted=False,
    rnodes=list(range(0, 41, 2)), rptraits=dict(type='exponential'),
    rhtraits=dict(type='sech2', zmax=6),
    vptraits=dict(type='arctan', direction='tan'),
    dptraits=dict(type='uniform'),
    clouds=dict(type='fixed_flux', cflux=1e-6))])
SLOW_VALUES = dict(
    xpos=0, ypos=0, posa=0, incl=45, vsys=0, rpt_a=1, rpt_s=8, rht_s=1,
    vpt_rt=3, vpt_vt=200, dpt_a=20)


def maps_of(galaxy, values, title=''):
    """The maps of a galaxy of the project 'study', to render."""
    return RenderTask(title, draw_maps, GalaxyMapsRequest(
        project='study', content=galaxy, values=values))


def test_a_long_render_is_announced_and_can_be_stopped(root):
    async def main():
        events = Events()
        seen = []

        async def listen():
            with events.subscribed() as published:
                async for event in published:
                    seen.append(event.render)
        listener = asyncio.create_task(listen())
        async with RenderPool(
                Workspace(root), events, size=1, moment=0.2) as pool:
            slow = asyncio.create_task(pool.render(
                maps_of(SLOW, SLOW_VALUES, 'galaxy slow, sky')))
            # Announced, and running: not waiting for its worker to
            # start
            await until(lambda: any(
                render.stage == 'evaluating' for render in pool.running()))
            render, = pool.running()
            assert render.title == 'galaxy slow, sky'
            pool.stop(render.id)
            with pytest.raises(Cancelled):
                await slow
            assert pool.running() == ()
            # Its worker was stopped: another renders the next
            result = await pool.render(
                maps_of(DISK, DISK_VALUES, 'disk'))
            assert 'surface_brightness' in result[1]
        listener.cancel()
        seen = [told for told in seen if told.id == render.id]
        assert (seen[0].state, seen[-1].state) == ('running', 'cancelled')
        orders = [told.order for told in seen]
        assert orders == sorted(set(orders))
    asyncio.run(main())


def test_a_waiting_render_is_dropped_when_its_client_goes(root):
    async def main():
        async with RenderPool(
                Workspace(root), Events(), size=1, moment=60) as pool:
            slow = asyncio.create_task(pool.render(
                maps_of(SLOW, SLOW_VALUES, 'galaxy slow, sky')))
            await asyncio.sleep(0.5)

            async def gone():
                """The client goes away at once."""
            # The one worker renders the slow one: this one waits, and
            # its client has gone
            with pytest.raises(Cancelled):
                await pool.render(maps_of(DISK, DISK_VALUES, 'disk'), gone)
            assert not slow.done()
            slow.cancel()
    asyncio.run(main())


def test_a_render_that_goes_on_without_its_client_is_stopped(root):
    # Also one whose client goes before it has run for the moment
    async def main():
        async with RenderPool(
                Workspace(root), Events(), size=1, moment=0.5) as pool:
            await pool.render(maps_of(DISK, DISK_VALUES, 'disk'))
            worker, = pool._workers

            async def gone():
                """The client goes away once the render runs."""
                while worker in pool._free:
                    await asyncio.sleep(0)
            with pytest.raises(Cancelled):
                await pool.render(maps_of(DISK, DISK_VALUES, 'disk'), gone)
            await asyncio.sleep(1)
            assert not worker.process.has_ended
            with pytest.raises(Cancelled):
                await pool.render(maps_of(SLOW, SLOW_VALUES), gone)
            assert not worker.process.has_ended
            await until(lambda: worker.process.has_ended)
    asyncio.run(main())


def test_the_errors_of_a_render_are_its_own(root):
    async def main():
        async with RenderPool(Workspace(root), Events()) as pool:
            with pytest.raises(Invalid, match="component"):
                await pool.render(maps_of(dict(components=[]), {}))
            # The worker goes on
            result = await pool.render(
                maps_of(DISK, DISK_VALUES, 'disk'))
            assert 'surface_brightness' in result[1]
    asyncio.run(main())


def test_a_mistake_of_the_code_in_a_render_is_logged(root, caplog):
    async def main():
        async with RenderPool(Workspace(root), Events()) as pool:
            with pytest.raises(Failed, match='NoneType'):
                await pool.render(RenderTask(
                    'broken', draw_maps, None))
    asyncio.run(main())
    assert 'Traceback' in caplog.text and 'NoneType' in caplog.text


def test_a_client_renders_and_stops_it(root, token):
    # Over HTTP, in the workers of a server as it is started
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
        # Again, as it has ended
        assert client.post(
            f'/api/v1/renders/{render.id}/stop').status_code == 204
        response = view(DISK, DISK_VALUES)
        assert 'surface_brightness' in read_arrays(response)[1]


@pytest.fixture
def card():
    """The configuration of the driver of a graphics card."""
    cards = [
        device.driver for device in find_devices()
        if device.driver['type'] == 'cuda']
    if not cards:
        pytest.skip("no CUDA GPU")
    return cards[0]


@pytest.fixture
def on_processor(root):
    """The context of a render on the processor."""
    return render_context(Workspace(root), dict(type='host'))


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
def test_a_worker_evaluates_a_cube_on_a_card(root, card, on_processor):
    request = SubjectRequest(GalaxyAlone(
        project='study', content=DISK, values=DISK_VALUES))

    async def main():
        async with RenderPool(Workspace(root), Events(), lambda: card) as pool:
            return await pool.render(request)
    cube, expected = (
        evaluated.items['spectra']['model'].array
        for evaluated in (asyncio.run(main()), request.render(on_processor)))
    np.testing.assert_allclose(cube, expected, atol=1e-3 * expected.max())


def test_a_worker_that_renders_nothing_is_ended(root):
    async def main():
        async with RenderPool(Workspace(root), Events(), size=1) as pool:
            async def render():
                disk = await pool.render(
                    maps_of(DISK, DISK_VALUES, 'disk'))
                worker, = pool._workers
                return worker, disk[1]['surface_brightness']
            first, light = await render()
            await pool.release(60)
            assert not first.process.has_ended
            await pool.release(0)
            assert first.process.has_ended and not pool._workers
            # Another starts for the next render, which is not ended as
            # it renders
            rendering = asyncio.create_task(render())
            while not rendering.done():
                await pool.release(0)
                await asyncio.sleep(0.01)
            second, again = await rendering
            assert second.process.pid != first.process.pid
            assert again.shape == light.shape
    asyncio.run(main())
