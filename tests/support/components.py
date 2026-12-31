"""
Components for the tests, as configurations.
"""


EXPONENTIAL = dict(type='exponential')
SECH2 = dict(type='sech2', zmax=8)
UNIFORM = dict(type='uniform')

# An arctan rotation curve
ROTATION = dict(type='arctan', direction='tan')


def disk(role, rnodes, **options):
    """
    A disk of a role (line, continuum or dust): thick with height
    traits, else thin. An exponential disk, which rotates if it emits
    lines, unless the options give other traits.
    """
    options = dict(rptraits=EXPONENTIAL) | (
        dict(vptraits=ROTATION, dptraits=UNIFORM) if role == 'line' else {}
        ) | options
    height = 'thick' if 'rhtraits' in options else 'thin'
    return dict(type=f'{role}_{height}_disk', rnodes=rnodes) | options
