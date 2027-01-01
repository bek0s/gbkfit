"""
Tests for the planes of a line of sight through galaxies
(gbkfit.model.components.depth).
"""

import numpy as np
import pytest

from gbkfit.model import DepthAxis
from gbkfit.model.components.depth import depth_line, most_planes


def axis(size, light_reach, beyond=True):
    """A depth axis of voxels of 1 arcsec, centred on 0."""
    return DepthAxis(size, 1.0, -(size / 2 - 0.5), light_reach, beyond)


def assert_line(axes, positions):
    """
    Check what every line of sight is: its planes follow one another,
    each galaxy has its voxels, and a plane with the light of a galaxy
    is short for its distance from it. Return its planes, and which of
    them are voxels.
    """
    line = depth_line(axes, positions)
    centres, lengths = line.planes
    fronts = centres - lengths / 2
    np.testing.assert_allclose(fronts[1:], fronts[:-1] + lengths[:-1])
    assert len(lengths) <= most_planes(axes)
    voxels = np.zeros(len(lengths), bool)
    for axis_, position, own in zip(axes, positions, line.voxels):
        voxels[own] = True
        np.testing.assert_allclose(lengths[own], 1)
        assert fronts[own][0] <= position - axis_.size / 2 + 1e-6
        assert fronts[own][-1] + 1 >= position + axis_.size / 2 - 1e-6
    for axis_, position in zip(axes, positions):
        distances = np.abs(centres - position) - lengths / 2
        lit = ~voxels & (distances < axis_.light_reach - 1e-6)
        # (the last one between two galaxies takes up to half a voxel)
        assert np.all(
            lengths[lit] <= np.maximum(0.12 * distances[lit], 1) + 0.5)
    return line.planes, voxels


def test_the_line_of_a_galaxy_goes_on_as_far_as_its_light():
    # On both sides, in planes that grow with the distance from it, none
    # shorter than a voxel
    (centres, lengths), voxels = assert_line([axis(10, 60)], [0.0])
    assert len(lengths) == most_planes([axis(10, 60)])
    np.testing.assert_allclose(centres, -centres[::-1], atol=1e-12)
    np.testing.assert_allclose(centres[voxels], np.arange(10) - 4.5)
    assert centres[-1] + lengths[-1] / 2 >= 60
    near = (centres - lengths / 2)[centres > 5]
    np.testing.assert_allclose(
        lengths[centres > 5], np.maximum(0.12 * near, 1))


@pytest.mark.parametrize('light_reach, beyond', [(5, True), (60, False)])
def test_the_line_of_a_galaxy_can_end_with_its_voxels(light_reach, beyond):
    # Where they hold its light, or if it does not go on beyond them
    _, voxels = assert_line([axis(10, light_reach, beyond)], [0.0])
    assert len(voxels) == 10 and voxels.all()


@pytest.mark.parametrize('beyond', [True, False])
@pytest.mark.parametrize('positions', [
    (0.0, 0.0, 0.0), (0.0, 3.3, -4.7), (0.0, 12.0, 23.0), (0.0, 25.5, 90.0),
    (0.0, -4000.0, 1e5)])
def test_galaxies_share_a_line_wherever_they_are(positions, beyond):
    # Over one another, touching, and apart: with planes between them as
    # far as their light goes, and one plane where there is none
    axes = [axis(10, 60, beyond), axis(20, 30, beyond), axis(11, 0, beyond)]
    (centres, lengths), _ = assert_line(axes, positions)
    front = min(p - a.size / 2 for a, p in zip(axes, positions))
    if beyond:
        assert centres[0] <= front
    else:
        assert centres[0] - lengths[0] / 2 == pytest.approx(front, abs=1)
