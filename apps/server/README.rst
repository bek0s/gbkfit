gbkfit-server
=============

The server of GBKFIT: it serves the projects of a folder (see
``gbkfit.project``) over HTTP, to the Studio and other clients: their
files, pictures of their data and models, their fits and preparations of
data (run by ``python -m gbkfit.tasks``), and their events.

Run it with ``gbkfit-server [FOLDER]``; it prints the link to connect
with. Its API is versioned (``/api/v1``), and its contract is
``openapi.json``. A change of a piece or of the notes names the revision
it is based on (``If-Match``), and is refused if there is another by now.

Install it from this directory with ``pip install .`` (it needs gbkfit).

The code
--------

It is in layers, each over those after it:

- ``api``: the routes (FastAPI), thin over the rest, which is plain Python
  without the web framework;
- ``server``: what works for the clients as long as the server runs;
- ``runs`` (the runs of fits, the preparations of data, the recipes) and
  ``rendering`` (the renders, in processes of their own);
- ``describe`` (what the library says of the options of the pieces) and
  ``views`` (cubes, datasets, instruments and lenses, to look at them);
- ``scene`` (where the light of a model is for an observation) and
  ``preferences`` (of the user of the pages);
- ``workspace``: the projects of the folder, with their files;
- ``processes`` (the workers, and what is said to them) and
  ``shared_work`` (what several clients ask for at once);
- ``arrays`` (how an answer of arrays is written), ``errors``, ``events``,
  ``background`` and ``settings``;
- ``model``: the base of the shapes of the contract, and those shared.

The docstring of each package says what its modules are for.

Add to it
---------

A view of cubes (e.g. their moments)
    What is asked for in ``views/requests.py``, and in ``AnyView``; what is
    answered in ``views/answers.py``, and in ``ViewAnswer``; and a function
    in ``views/cut.py``, which ``cut`` calls. ``/views`` and
    ``/evaluations`` then take it.
A render (e.g. of a galaxy in 3d)
    In ``rendering``, the body of its route, and a function that draws it in
    a worker (see ``draw_volume``); a route gives both to
    ``server.renders.render``, as a ``RenderTask``. One without a body, as
    those of a run, is a class with a ``title`` and a method ``render`` (see
    ``RunLightRequest``). If it has a ``model_key``, the worker keeps what
    it loads (see ``RenderContext.loaded``).
An event (e.g. of a run that changed)
    A shape whose ``type`` is its name, beside what it tells of; in
    ``ServerEvent`` of ``server.py``, and what it changes in ``Snapshot``.
    What publishes it is given a ``Publisher`` of it: ``pyright`` tells if
    ``ServerEvent`` lacks it.
A route
    In the module of its subject in ``api/routes``; the name of its
    function, a verb first, is that of its operation. What it takes and
    answers are shapes (see ``model.Model``) of the package that does the
    work. What holds for all routes is said once, in
    ``api/introduction.py``.

Then write the contract again (``python -m gbkfit_server.api >
openapi.json``), and the types of the page (``npm run api``, see
``../studio``).

Check it
--------

With ``pip install --group check``: ``ruff check``, ``lint-imports`` (the
layers), ``pyright`` and ``pytest``. The tests of a module alone are in
the folder of its package in ``tests``. What clients are told is tested in
``tests/api``, by subject: most of ``describe``, ``scene`` and
``rendering`` is tested there. The modules beside these folders are what
tests share, e.g. projects (``builders.py``) and what stands in for the
workers (``stand_ins.py``).
