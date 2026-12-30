"""
What renders models, whatever they are, in processes of their own: the
server stays free while they work, and one can be stopped.

What is asked of a worker is a RenderTask (see task), which is given a
RenderContext (see context). The RenderPool of the server (see pool)
gives each to a worker (see worker), which keeps the models that it
loaded last (see kept). What there is to render is in
gbkfit_server.drawing and gbkfit_server.evaluation.

Nothing is imported here: a worker imports what it needs.
"""
