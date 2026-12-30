"""
Models through observations, and what else a fit is looked at by.

The evaluations of the server (see evaluations) are of subjects (see
subjects), each evaluated in a worker of the renders (see evaluated):

- A galaxy, alone or through an observation (see alone and through).
- A setup, or a run at its best fit, which is read (see setup_source),
  loaded (see loaded_setup) and evaluated (see evaluated_setup).

The curves of the galaxies of a fit are in setup_curves, and the light
of a run in run_light.

Nothing is imported here: a worker of the renders imports what it needs.
"""
