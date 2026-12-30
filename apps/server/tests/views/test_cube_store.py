"""The cubes that are kept in memory for views."""

import asyncio

import numpy as np
import pytest

from gbkfit_server.errors import Cancelled
from gbkfit_server.files.states import NO_FILES, FileStates
from gbkfit_server.views.cube_store import CubeStore
from gbkfit_server.views.cubes import Cube, Cubes

from waiting import until


async def stays():
    """Wait forever, like a client that does not go away."""
    await asyncio.Event().wait()


class Maker:
    """
    Makes cubes of 4 bytes for a store, and records which were made.
    """

    def __init__(self, store, files=lambda: NO_FILES):
        self._store = store
        self._files = files
        self.made = []

    async def __call__(self, key, size=1, model=None):
        async def make(gone):
            self.made.append(key)
            array = np.zeros((1, 1, size), np.float32)
            return Cubes(key, {'array': {'data': Cube(array)}}, self._files())
        return await self._store.get(key, make, stays, model)


def test_the_cubes_kept_are_those_last_used():
    async def main():
        # Two cubes fit. A third replaces the one that was used longest
        # ago. A cube that is larger than the store is kept alone.
        store = CubeStore(8)
        get = Maker(store)
        first = await get('a')
        await get('b')
        assert await get('a') is first
        await get('c')
        await get('a')
        assert get.made == ['a', 'b', 'c']
        await get('b')
        assert get.made == ['a', 'b', 'c', 'b']
        large = await get('large', 10)
        assert await get('large') is large
        # Cubes that were not used for some time are released
        store.release(60)
        assert await get('large') is large
        store.release(0)
        assert await get('large') is not large
    asyncio.run(main())


def test_a_model_whose_values_change_leaves_few_cubes():
    async def main():
        get = Maker(CubeStore(2 ** 20))
        await get('other', model='halo')
        for value in range(9):
            await get(f'disk {value}', model='disk')
        # The last cubes of the disk are kept, and so is the cube of the
        # other model
        made = list(get.made)
        for value in range(5, 9):
            await get(f'disk {value}', model='disk')
        await get('other', model='halo')
        assert get.made == made
        await get('disk 4', model='disk')
        assert get.made == [*made, 'disk 4']
    asyncio.run(main())


def test_what_is_measured_takes_room_with_the_cubes():
    async def main():
        store = CubeStore(12)
        get = Maker(store)
        measured = []

        def measure(cubes, what):
            def work():
                measured.append(what)
                return np.zeros(4, bool)
            return cubes.items['array']['data'].measures.get(what, work)
        old, new = await get('old'), await get('new')
        # The measurement is made once and then kept if there is space
        measure(old, 'mask')
        await get('new')
        measure(old, 'mask')
        assert measured == ['mask']
        # If space is short, the measurements of the cube used longest
        # ago are deleted first, and then the cube itself
        measure(new, 'mask 1')
        await get('new')
        assert get.made == ['old', 'new']
        measure(old, 'mask')
        assert measured == ['mask', 'mask 1', 'mask']
        measure(new, 'mask 2')
        await get('new')
        assert await get('old') is not old
    asyncio.run(main())


def test_cubes_are_made_again_once_their_files_change(tmp_path):
    async def main():
        file = tmp_path / 'cube.fits'
        file.write_text('one')
        since = file.stat().st_mtime_ns + 10 ** 9
        get = Maker(
            CubeStore(2 ** 20),
            lambda: FileStates.of([str(file)], since))
        first = await get('a')
        assert await get('a') is first
        file.write_text('another')
        second = await get('a')
        assert second is not first and second.revision != first.revision
        file.unlink()
        assert await get('a') is not second
    asyncio.run(main())


def test_a_file_that_changes_as_it_is_read_is_read_again(tmp_path):
    file = tmp_path / 'cube.fits'
    file.write_text('one')
    changed = file.stat().st_mtime_ns
    assert not FileStates.of([str(file)], changed - 10 ** 9).are_current()
    assert FileStates.of([str(file)], changed + 10 ** 9).are_current()


def test_cubes_asked_for_at_once_are_made_once():
    async def main():
        store, ready = CubeStore(2 ** 20), asyncio.Event()
        made, left = [], []

        async def make(gone):
            made.append(1)
            leaving = asyncio.ensure_future(gone())
            await asyncio.wait(
                {leaving, asyncio.ensure_future(ready.wait())},
                return_when=asyncio.FIRST_COMPLETED)
            left.append(leaving.done())
            return Cubes('a', {})

        def client():
            """
            Return an event that makes a client go away, and the request
            of the client.
            """
            goes = asyncio.Event()
            return goes, asyncio.create_task(store.get('a', make, goes.wait))
        (goes, first), (_, second) = client(), client()
        await until(lambda: made)
        # The first client goes away. The second still gets the cubes.
        goes.set()
        with pytest.raises(Cancelled):
            await first
        ready.set()
        assert (await second).of == 'a'
        assert (made, left) == ([1], [False])
        # Both clients go away. Then the function that makes the cubes
        # is told so.
        store.release(0)
        ready.clear()
        (one, first), (other, second) = client(), client()
        await until(lambda: len(made) == 2)
        one.set()
        other.set()
        with pytest.raises(Cancelled):
            await second
        await until(lambda: left == [False, True])
        with pytest.raises(Cancelled):
            await first
    asyncio.run(main())
