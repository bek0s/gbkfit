"""The kinds of renders that the workers do (see worker)."""

from collections.abc import Callable
from typing import Any

from .cube import render_cube
from .extra import render_extra
from .fit_curves import run_curves, setup_curves
from .maps import render_galaxy
from .observed import observe_galaxy
from .setup import observe_setup, setup_fluxes
from .volume import render_volume


__all__ = [
    'KINDS'
]


# The kinds of renders, each by the function that does it
KINDS: dict[str, Callable[..., Any]] = dict(
    galaxy=render_galaxy,
    volume=render_volume,
    extra=render_extra,
    cube=render_cube,
    observed=observe_galaxy,
    setup_observed=observe_setup,
    setup_fluxes=setup_fluxes,
    setup_curves=setup_curves,
    run_curves=run_curves)
