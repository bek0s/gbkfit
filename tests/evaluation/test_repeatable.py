"""
Tests that the components of depth, smooth or of clouds, give the same
bits on every evaluation, on every driver: fits take finite differences
of the model, which would amplify the rounding of sums added up in a
different order (see also test_mcdisk_gives_the_same_bits_every_time,
of the maps of the clouds, and
test_the_fields_of_clouds_are_the_same_bits_every_time).
"""

import numpy as np
import pytest


KINEMATICS = dict(
    vptraits=dict(type='uniform', direction='tan'),
    dptraits=dict(type='uniform'))

# The components (each with its parameters), many voxels or clouds of
# each spaxel of which add to the spaxel: a disk, a warped disk, whose
# rings cross, a cone, a spheroid, a bar, and disks of clouds of each
# kind
NNODES = 12
DISK = dict(
    type='line_thick_disk', loose=False, tilted=False,
    rnodes=list(range(NNODES)), rptraits=dict(type='exponential'),
    rhtraits=dict(type='sech2', zmax=4), **KINEMATICS)
DISK_PROPERTIES = dict(rpt_a=1, rpt_s=4, rht_s=1, vpt_vt=150, dpt_a=20)
COMPONENTS = dict(
    disk=(DISK, DISK_PROPERTIES),
    warped_disk=(DISK | dict(tilted=True), DISK_PROPERTIES | dict(
        posa=np.linspace(30, 50, NNODES).tolist(),
        incl=np.linspace(60, 80, NNODES).tolist())),
    cone=(dict(type='line_cone', rnodes=[0, 4, 8, 12],
               rptraits=dict(type='uniform'),
               rhtraits=dict(type='gauss', zmax=4),
               vptraits=dict(type='uniform', direction='out'),
               dptraits=dict(type='uniform')),
          dict(wall=30, rpt_a=1, rht_s=1, vpt_vo=150, dpt_a=20)),
    spheroid=(dict(type='line_spheroid', rmax=16,
                   profile=dict(type='sersic'),
                   shape=dict(type='flattened'), **KINEMATICS),
              dict(ie=1, re=4, n=1.5, q=0.6, vpt_vt=150, dpt_a=20)),
    bar=(dict(type='line_thick_bar', rmax=16, profile=dict(type='sersic'),
              shape=dict(type='boxy'), **KINEMATICS),
         dict(ie=1, re=4, n=1.5, p=0.5, q=0.3, c0=1, azim=40, omega=10,
              vpt_vt=150, dpt_a=20)),
)
CLOUDS = dict(type='fixed_count', nclouds=50_000)
RANDOM_CLOUDS = CLOUDS | dict(sampling='random', deposit='nearest')
FLUX_CLOUDS = dict(type='fixed_flux', cflux=0.002)
COMPONENTS |= dict(
    clouds=(DISK | dict(clouds=CLOUDS), DISK_PROPERTIES),
    random_clouds=(DISK | dict(clouds=RANDOM_CLOUDS), DISK_PROPERTIES),
    flux_clouds=(DISK | dict(clouds=FLUX_CLOUDS), DISK_PROPERTIES),
    warped_clouds=(
        COMPONENTS['warped_disk'][0] | dict(clouds=CLOUDS),
        COMPONENTS['warped_disk'][1]))
GEOMETRY = dict(vsys=0, xpos=0.5, ypos=-1, posa=30, incl=60)

# A disk of dust, smooth or of clouds, which dims the light behind it
DUST = dict(
    type='dust_thick_disk', name='dust', loose=False, tilted=False,
    rnodes=list(range(NNODES)), rptraits=dict(type='exponential'),
    rhtraits=dict(type='sech2', zmax=4))
DUSTS = dict(
    smooth=DUST,
    clouds=DUST | dict(clouds=dict(type='fixed_count', nclouds=20_000)))
DUST_PROPERTIES = dict(
    dust_xpos=0, dust_ypos=0, dust_posa=30, dust_incl=60, dust_rpt_a=0.2,
    dust_rpt_s=4, dust_rht_s=1)

# A spectral cube and an image, of 24 by 24 pixels (of the lines)
OBSERVATIONS = [
    dict(type='pixel_spectra', size=[24, 24], step=[1, 1],
         spectral=dict(size=40, step=10, convention='relativistic')),
    dict(type='pixel_brightness', size=[24, 24], step=[1, 1])]


@pytest.mark.parametrize('dtype', ['float32', 'float64'])
@pytest.mark.parametrize('dust', [None, *DUSTS])
@pytest.mark.parametrize('kind', COMPONENTS)
def test_components_of_depth_give_the_same_bits_every_time(
        driver, evaluate_cases, kind, dust, dtype):
    component, properties = COMPONENTS[kind]
    components = [component | dict(name='light')] + (
        [DUSTS[dust]] if dust else [])
    properties = {
        f'light_{name}': value
        for name, value in (GEOMETRY | properties).items()}
    if dust:
        properties |= DUST_PROPERTIES
    for observation in OBSERVATIONS:
        case = dict(
            driver=dict(type=driver.type()),
            observation=observation | dict(dtype=dtype),
            depth=dict(step=0.5), tracer=dict(type='lines'),
            galaxy=dict(components=components))
        (model, _), (again, _) = (
            evaluate_cases([case], properties) for _ in range(2))
        for key, data in model[0].items():
            assert data.data.any()
            np.testing.assert_array_equal(
                again[0][key].data, data.data, key)
