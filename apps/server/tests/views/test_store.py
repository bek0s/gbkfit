"""The cubes kept for their views."""

import numpy as np
import pytest

from gbkfit_server.errors import Gone
from gbkfit_server.views.cube import Cube
from gbkfit_server.views.store import CubeStore, Views
from gbkfit_server.workspace.workspace import Workspace


def test_the_cubes_kept_are_those_used():
    # Room for two: a third takes the place of the one not used for
    # longest; one larger than the room is kept alone
    cubes = [Cube.of(np.full((1, 2, 2), i, dtype=float)) for i in range(3)]
    store = CubeStore(2 * cubes[0].values.nbytes)

    def kept():
        return [key for key in ('a', 'b', 'c', 'large') if store.get(key)]
    store.put('a', cubes[0])
    store.put('b', cubes[1])
    assert store.get('a') is cubes[0]
    store.put('c', cubes[2])
    assert kept() == ['a', 'c']
    store.put('large', Cube.of(np.zeros((5, 5, 5))))
    assert kept() == ['large']
    # Those not used for a while are released
    store.release(60)
    assert kept() == ['large']
    store.release(0)
    assert kept() == []


def test_what_is_measured_of_a_cube_takes_room_with_it():
    cubes = [Cube.of(np.zeros((1, 2, 2))) for _ in range(2)]
    size = cubes[0].values.nbytes
    store = CubeStore(3 * size)
    measured = []

    def measure(key, what):
        def work():
            measured.append(what)
            return np.zeros(size, bool)
        store.measured(key, what, work)
    store.put('old', cubes[0])
    store.put('new', cubes[1])
    # Measured once; its room is taken from what the other one, used
    # longest ago, has measured, then from itself, and from the first
    # measured of its own
    measure('old', 'mask')
    measure('new', 'mask 1')
    measure('new', 'mask 1')
    assert measured == ['mask', 'mask 1']
    assert store.get('old') is not None
    measure('new', 'mask 2')
    assert store.get('old') is None
    measure('new', 'mask 3')
    measure('new', 'mask 2')
    measure('new', 'mask 1')
    assert measured == ['mask', 'mask 1', 'mask 2', 'mask 3', 'mask 1']
    # Of a cube that is not kept, it is not kept either
    measure('old', 'mask')
    measure('old', 'mask')
    assert measured[-2:] == ['mask', 'mask']


def test_a_cube_made_that_nothing_used_is_gone(tmp_path):
    views = Views(Workspace(str(tmp_path)), 2 ** 20)
    path = views.put(Cube.of(np.ones((2, 3, 3))))
    assert views.channel(path, 0, 1).shape == (3, 3)
    views.release(0)
    with pytest.raises(Gone, match='no longer in memory'):
        views.channel(path, 0, 1)
