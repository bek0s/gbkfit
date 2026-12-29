"""
The renders of models, in processes of their own: the server stays free
while they work, and one can be stopped.

What is asked of a worker is a RenderRequest (see request), which is
given a RenderContext (see context). The RenderPool of the server (see
pool) gives each to a worker (see worker), which keeps the models that
it loaded last (see kept).

- Models through an observation (see evaluations and evaluated): of a
  galaxy (see alone and through); of a setup or of a run, which is read
  (see setup_source), loaded (see loaded_setup) and evaluated (see
  evaluated_setup).
- What else a fit is looked at by: the curves of its galaxies (see
  setup_curves), and the light of a run (see run_light).
- Galaxies as they are built: their curves, and, through ideal
  observations (see ideal), their maps, their light in 3d (see volume)
  and any other output of the library (see extra).

Nothing is imported here: a worker imports what it needs.
"""
