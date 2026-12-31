"""
The parts of the model of an observation, and their light. A part is a
galaxy or a component of a galaxy, seen alone.
"""

import numpy as np
import pytest

import gbkfit.units
from gbkfit.lensing import Lens, LensSIE
from gbkfit.model import galaxy_parser
from gbkfit.observation import ObservationGroup, observation_parser
from gbkfit.params import ParamSpace
from gbkfit_server.scene.light import light_of
from gbkfit_server.scene.parts import Part, part_model, parts_of


LINES = ['halpha', 'nii6583']
RINGS = dict(loose=False, tilted=False, rnodes=list(range(9)))
FRAME = dict(xpos=0, ypos=0, posa=30, incl=60)
VELOCITIES = dict(vsys=0, vpt_vt=60, dpt_a=20)


def gas(name, **options):
    """Return a thick disk of rotating gas."""
    return dict(
        type='line_thick_disk', name=name, rptraits=dict(type='exponential'),
        rhtraits=dict(type='sech2', zmax=2),
        vptraits=dict(type='uniform', direction='tan'),
        dptraits=dict(type='uniform')) | RINGS | options


def dust(name):
    """Return a thick disk of dust with a grey extinction."""
    return dict(
        type='dust_thick_disk', name=name, rptraits=dict(type='exponential'),
        rhtraits=dict(type='sech2', zmax=1)) | RINGS


def cube(**options):
    """Return a cube whose channels cover halpha and nii6583."""
    return dict(
        type='pixel_spectra', size=[24, 24], step=[1, 1],
        spectral=dict(size=60, step=40, rval=400, rest='6564.6 Angstrom',
                      convention='optical'),
        instrument=dict(psf=dict(type='gauss', fwhm=3))) | options


def values_of(name, light, **values):
    """
    Return the values of a component, with the names that the parameters
    have in a group.
    """
    return {f'{name}_{key}': value for key, value in (
        FRAME | dict(rpt_a=light, rpt_s=2, rht_s=0.5) | values).items()}


def planned(galaxies, observation, properties, **options):
    """
    Return the plan of galaxies seen by an observation, and the values
    of the parameters.
    """
    group = ObservationGroup(
        galaxy_parser.load(galaxies), observation_parser.load(observation),
        **options)
    values = ParamSpace.from_properties(group.pdescs(), properties).evaluate()
    return group.plan(reference=values), values


def dusty_pair(seen=None):
    """
    Return the plan and the values of a cube of two galaxies. 'near' has
    two disks of gas and a disk of dust. 'far' lies behind it and has
    one disk of gas.
    """
    return planned(
        [dict(name='near', components=[
            gas('disk', lines=LINES), gas('inner', lines=LINES),
            dust('dust')]),
         dict(name='far', components=[gas('disk', lines=LINES)])],
        cube(),
        values_of('near_disk', 1, nii6583_ratio=0.5, **VELOCITIES)
        | values_of('near_inner', 2, nii6583_ratio=2, **VELOCITIES)
        | values_of('near_dust', 1)
        | values_of('far_disk', 1, nii6583_ratio=0.3, **VELOCITIES),
        depth_order=['near', 'far'], seen=seen)


def test_the_parts_of_a_model_sum_to_it():
    # The dust dims all parts, also the galaxy behind it
    plan, values = dusty_pair()
    parts = {part.name: part for part in parts_of(plan.group(), 0)}
    assert list(parts) == ['near', 'near.disk', 'near.inner', 'far']
    whole = plan.model_h(values)[0]['spectra'].data.copy()
    models = {
        name: part_model(plan, 0, part, values)['spectra'].data
        for name, part in parts.items()}
    tolerance = 1e-5 * whole.max()
    np.testing.assert_allclose(
        models['near'] + models['far'], whole, atol=tolerance)
    np.testing.assert_allclose(
        models['near.disk'] + models['near.inner'], models['near'],
        atol=tolerance)
    assert models['near.inner'].max() > 0.1 * whole.max()


def test_a_model_of_one_part_has_none():
    plan, _ = planned(
        [dict(components=[gas('disk'), dust('dust')])], cube(),
        values_of('disk', 1, **VELOCITIES) | values_of('dust', 1))
    assert parts_of(plan.group(), 0) == []


def test_the_light_is_of_each_line_and_without_the_dust():
    plan, values = dusty_pair()
    result = light_of(plan, 0, values)
    # Without data the light has no unit
    assert result.unit is None
    found = {(p.galaxy, p.component, p.line): p for p in result.parts}
    assert list(found) == [
        (galaxy, component, line)
        for galaxy, component in (
            ('near', 'disk'), ('near', 'inner'), ('far', 'disk'))
        for line in LINES]
    assert sum(p.flux for p in result.parts) == pytest.approx(
        result.total, rel=1e-5)
    for galaxy, component, ratio in (
            ('near', 'disk', 0.5), ('near', 'inner', 2), ('far', 'disk', 0.3)):
        first, second = (found[galaxy, component, line] for line in LINES)
        assert second.flux == pytest.approx(ratio * first.flux, rel=1e-3)
        assert second.unattenuated_flux == pytest.approx(
            ratio * first.unattenuated_flux, rel=1e-3)
        assert 0 < first.flux < 0.9 * first.unattenuated_flux
    # The light of the galaxy behind equals its light without the galaxy
    # in front
    alone, values = dusty_pair(seen=[['far']])
    assert light_of(alone, 0, values).total == pytest.approx(sum(
        found['far', 'disk', line].unattenuated_flux for line in LINES), rel=1e-4)


@pytest.mark.parametrize('observation, expected, unit', [
    # The cube is integrated over the area of the beam and over the
    # velocities
    (cube(unit='Jy/beam'), 40 / (np.pi / (4 * np.log(2)) * 9), 'Jy km/s'),
    # The cube is integrated over the wavelengths of its channels
    (cube(unit='1e-20 erg/s/cm2/Angstrom'),
     6564.6 * 40 / 299792.458, '1e-20 erg/s/cm2'),
    # The image is integrated over the solid angle
    (dict(type='pixel_brightness', size=[24, 24], step=[0.5, 0.5],
          unit='mJy/arcsec2'), 0.25, 'mJy'),
])
def test_a_flux_has_the_unit_of_the_light(observation, expected, unit):
    kind = 'line' if observation['type'] == 'pixel_spectra' else 'continuum'
    motions = dict(
        vptraits=dict(type='uniform', direction='tan'),
        dptraits=dict(type='uniform')) if kind == 'line' else {}
    plan, values = planned(
        dict(components=[dict(
            type=f'{kind}_thin_disk', rptraits=dict(type='exponential'))
            | RINGS | motions]), observation,
        FRAME | dict(rpt_a=1, rpt_s=2)
        | (VELOCITIES if kind == 'line' else {}))
    result = light_of(plan, 0, values)
    [data] = [item.data for item in plan.model_h(values)[0].values()]
    assert result.total == pytest.approx(
        data.sum(dtype=float) * expected, rel=1e-6)
    assert result.unit == gbkfit.units.format_unit(
        gbkfit.units.parse_unit(unit))
    [part] = result.parts
    assert part.flux == pytest.approx(result.total)
    assert part.unattenuated_flux is None


def test_the_light_is_without_the_sky_background():
    # The sky is in the model, but it is not light of a galaxy
    def seen(**values):
        plan, values = planned(
            dict(components=[dict(
                type='continuum_thin_disk',
                rptraits=dict(type='exponential')) | RINGS]),
            dict(
                type='pixel_brightness', name='image', size=[24, 24],
                background='plane'),
            dict(FRAME, rpt_a=1, rpt_s=2, image_background_dy=0) | values)
        part = Part('disk', 0, 0)
        return (
            plan.model_h(values)[0]['brightness'].data,
            part_model(plan, 0, part, values)['brightness'].data,
            light_of(plan, 0, values))
    model, disk, light = seen(image_background=5, image_background_dx=0.1)
    dark, dark_disk, dark_light = seen(
        image_background=0, image_background_dx=0)
    assert model.min() > 3
    np.testing.assert_array_equal(disk, dark)
    np.testing.assert_array_equal(dark_disk, dark)
    assert light == dark_light


def test_the_parts_before_and_behind_a_lens_sum_to_the_image():
    def galaxy(name, redshift):
        return dict(name=name, redshift=redshift, components=[dict(
            type='continuum_thin_disk', name='disk',
            rptraits=dict(type='gauss'), **RINGS)])
    plan, values = planned(
        [galaxy('lens', 0.5), galaxy('arc', 2)],
        dict(type='pixel_brightness', size=[40, 40], step=[0.05, 0.05]),
        {f'{name}_disk_{key}': value for name in ('lens', 'arc')
         for key, value in (
             FRAME | dict(xpos=0.1, rpt_a=1, rpt_s=0.15)).items()}
        | dict(mass_sie_theta_e=0.5, mass_sie_q=1, mass_sie_posa=0,
               mass_sie_xpos=0, mass_sie_ypos=0),
        lenses=[Lens('mass', 0.5, LensSIE(), 2)])
    whole = plan.model_h(values)[0]['brightness'].data.copy()
    lens, arc = (
        part_model(plan, 0, part, values)['brightness'].data
        for part in parts_of(plan.group(), 0))
    np.testing.assert_allclose(lens + arc, whole, atol=1e-5 * whole.max())
    # The arc must not be where the galaxy would be without the lens
    assert arc.sum() > 1.5 * lens.sum()
    assert np.hypot(*(np.argwhere(arc == arc.max())[0] - 19.5)) > 8
