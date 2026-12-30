"""
The evaluation of models through observations.

The server evaluates subjects (see evaluations and subjects). The work
is done by the workers of the renders, and the result is an Evaluated
(see evaluated). A subject is one of:

- a galaxy, alone or through an observation (see alone and through)
- a setup, or a run at its best fit, which is read (see setup_source),
  loaded (see loaded_setup) and evaluated (see evaluated_setup)

The curves of the galaxies of a setup or a run are in setup_curves, and
the light of a run is in run_light.

This module imports nothing, so that a worker imports only the modules
that it needs.
"""
