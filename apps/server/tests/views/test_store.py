"""The cubes kept for their views."""

import numpy as np
import pytest

from gbkfit_server.errors import Gone
from gbkfit_server.views.cube import Cube
from gbkfit_server.views.store import KeptCubes, Views
from gbkfit_server.workspace.workspace import Workspace


def test_the_cubes_kept_are_those_used():
    # Room for two: a third takes the place of the one not used for
    # longest; one larger than the room is kept alone
    cubes = [Cube.of(np.full((1, 2, 2), i, dtype=float)) for i in range(3)]
    kept = KeptCubes(2 * cubes[0].values.nbytes)
    assert kept.put('a', cubes[0]) == kept.put('b', cubes[1]) == []
    assert kept.get('a') is cubes[0]
    assert kept.put('c', cubes[2]) == ['b']
    assert kept.get('b') is None
    assert kept.put('large', Cube.of(np.zeros((5, 5, 5)))) == ['a', 'c']
    # Those not used for a while are released
    assert kept.release(60) == []
    assert kept.release(0) == ['large']


def test_a_cube_made_that_nothing_used_is_gone(tmp_path):
    views = Views(Workspace(str(tmp_path)))
    path = views.put(Cube.of(np.ones((2, 3, 3))))
    assert views.channel(path, 0, 1).shape == (3, 3)
    views.release(0)
    with pytest.raises(Gone, match='no longer in memory'):
        views.channel(path, 0, 1)
