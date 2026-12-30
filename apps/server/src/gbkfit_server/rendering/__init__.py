"""
The rendering of models, in processes of their own. The server can then
answer other requests during a render, and can stop a render.

A render is a RenderTask (see task). The RenderPool of the server (see
pool) gives the task to a worker (see worker), which runs it with a
RenderContext (see context). A worker keeps the models that it loaded
last (see kept). The renders themselves are in gbkfit_server.drawing and
gbkfit_server.evaluation.

This module imports nothing, so that a worker imports only the modules
that it needs.
"""
