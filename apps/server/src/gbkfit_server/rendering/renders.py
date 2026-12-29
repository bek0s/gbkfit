"""
The kinds of renders that the workers do (see worker), and their
answers.
"""

import pickle
import traceback
from collections.abc import Callable, Mapping
from typing import Any

from gbkfit.config import error_message
from gbkfit_server.errors import Invalid, NotFound

from .context import RenderContext
from .cube import render_cube
from .extra import render_extra
from .fit_curves import run_curves, setup_curves
from .maps import render_galaxy
from .observed import observe_galaxy
from .setup import observe_setup, setup_fluxes
from .volume import render_volume


__all__ = [
    'KINDS',
    'answer'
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


def answer(
        context: RenderContext, request: Mapping[str, Any],
        tell: Callable[[str], None]
) -> tuple[dict[str, Any], bytes]:
    """
    Render a request, telling the stages it reaches, and return the
    header and the data of its answer (see worker).
    """
    context.use(request['driver'])
    try:
        result = KINDS[request['kind']](
            context, **request['args'], progress=tell)
    # Named by its class of errors, which the pool knows, not by its
    # own, e.g. of the galaxy without light of the renders
    except (Invalid, NotFound) as e:
        name = 'Invalid' if isinstance(e, Invalid) else 'NotFound'
        return dict(type='error', error=name, message=str(e)), b''
    # Any other error is a failure of the render, perhaps a mistake of
    # the code, and the worker goes on
    except Exception as e:  # noqa: BLE001
        return dict(
            type='error', error='Failed', message=error_message(e),
            traceback=traceback.format_exc()), b''
    return dict(type='result'), pickle.dumps(result)
