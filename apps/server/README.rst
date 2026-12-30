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
- ``server``: puts the parts below together, for as long as it runs;
- ``evaluation`` (models through observations: galaxies, setups and runs)
  and ``drawing`` (galaxies as they are built), both made by the workers of
  ``rendering``, which keep the models that they load;
- ``recipes`` (what a fit was run with), ``runs`` (the fits) and ``tasks``
  (what runs in a process of its own, and the preparations of data);
- ``describe`` (what the library says of the options of the pieces) and
  ``views`` (cubes, datasets, instruments and lenses, to look at them);
- ``scene`` (where the light of a model is for an observation);
- ``workspace``: the projects of the folder, with their files;
- ``processes`` (how one is started, and what is said to it) and
  ``shared_work`` (what several clients ask for at once);
- ``arrays`` (how an answer of arrays is written), ``errors``, ``events``,
  ``background``, ``limits`` and ``files``;
- ``model``: the base of the shapes of the contract, and those shared.

``preferences`` (of the user of the pages) is beside ``rendering``.

The docstring of each package says what its modules are for.

Add to it
---------

A view of cubes (e.g. their moments)
    What is asked for in ``views/requests.py``, and in ``AnyView``; what is
    answered in ``views/answers.py``, and in ``ViewAnswer``; and a function
    in ``views/cut.py``, which ``cut`` calls. ``/views`` and
    ``/evaluations`` then take it.
A render (e.g. of a galaxy in 3d)
    In ``drawing`` (of a galaxy) or ``evaluation`` (of a setup or a run),
    the body of its route, and a function that returns the ``RenderTask``
    of it (see ``drawing/volume.py``): its title, and the function that a
    worker calls. The route gives it to ``server.renders.render``. If it has
    a ``model_key``, the worker keeps what it loads (see
    ``RenderContext.loaded``).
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
``tests/api``, by subject: most of ``describe``, ``scene``, ``drawing``
and ``evaluation`` is tested there. The modules beside these folders are
what tests share, e.g. projects (``builders.py``) and what stands in for
the workers (``stand_ins.py``).
