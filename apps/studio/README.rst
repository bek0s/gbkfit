gbkfit-studio
=============

The Studio of GBKFIT: a page in the browser to work on the projects of a
folder. It shows their datasets, observations, galaxies and lenses, edits
and previews them, fits them, and compares the fits. gbkfit-server serves
it.

Run
---

``gbkfit-studio [FOLDER]`` starts the server of a folder and opens the
page. It takes the options of ``gbkfit-server``. Node.js is not needed:
the package ships the built page.

Develop
-------

The page is written in TypeScript, with React and Vite, in ``web/``. With
Node.js, in this folder:

``npm ci``
    Install the packages.
``npm run dev``
    Serve the page as it is written, with the API of the server on port
    8765, or of the one that ``GBKFIT_SERVER`` names (its address).
``npm run check``
    Check the types, the rules of the code, its format, what is unused,
    and run the tests.
``npm run format``
    Format the code.
``npm run build``
    Build the page into ``src/gbkfit_studio/page``, which the package
    ships: a package is built after it, and not without it.
``npm run api``
    Write the types of the API (``web/shared/api/contract.d.ts``) from
    the contract of the server (``../server/openapi.json``). ``dev``,
    ``check`` and ``build`` do so first.
``python -m palette``
    Write the themes and the colour maps again (see ``palette/``).

The code of the page is in layers. Each imports only from those under it,
and ``npm run check`` sees to that (see ``oxlint.config.ts``)::

    web/
      app/        what starts the page, and its frame: the bars, the rail
      screens/    a folder for each screen; none imports another
      features/   the parts that several screens share
        viewers/      the pictures of cubes and maps
        data-files/   the files of a dataset, chosen and uploaded
        parameters/   the rows of parameters and of their values
        parts/        the lists of the parts of a galaxy or a lens
        options/      the rows of options, made from the schema of the library
        projects/     a new project, and one of an older GBKFIT
        drafts/       edits: undo and redo, and their saving
        pieces/       the head, the menu and the tables of the pieces
        fits/         the table of fits, with what runs each
        board/        data and models compared, picture by picture
      entities/   what the page knows of projects, galaxies, fits, ...:
                  their options, rules and texts, and nothing drawn
      shared/     what any page could use
        api/          the server: its contract, its client, its answers
        lib/          numbers, units, the sky, files
        design/       the themes, the fonts and the styles
        ui/           the controls
        plot/         curves
        map/          pictures of the sky
        figure/       a picture saved as a file

Another folder is imported by the alias ``@/`` (``@/shared/lib/format``),
and a file of the same folder by its relative path. A test stands beside
what it tests.
