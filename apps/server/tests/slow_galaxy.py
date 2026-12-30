"""
A thick disk with so many clouds that a render takes seconds or more.
"""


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
