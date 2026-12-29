gbkfit-server
=============

The server of GBKFIT: it serves the projects of a folder (see
``gbkfit.project``) over HTTP, to the Studio and other clients: their
files, their fits and preparations of data (run by ``python -m
gbkfit.tasks``), and their events.

Run it with ``gbkfit-server [FOLDER]``; it prints the link to connect
with. Its API is versioned (``/api/v1``), and its contract is
``openapi.json`` (``python -m gbkfit_server.api > openapi.json``). A change
of a piece or of the notes names the revision it is based on (``If-Match``),
and is refused if there is another by now.

The code is in layers, each over those after it:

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
- ``processes``: the workers, what is said to them, and the answers of
  arrays;
- ``errors``, ``events``, ``background`` and ``settings``;
- ``model``: the base of the shapes of the contract, and those shared.

``lint-imports`` checks them (see ``pyproject.toml``).

Install it from this directory with ``pip install .`` (it needs gbkfit).
