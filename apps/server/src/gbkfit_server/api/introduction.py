"""
The introduction of the contract: what a client needs to know about the
whole API, before the operations. Each subject has a section.
"""

from collections.abc import Mapping
from http import HTTPStatus

from gbkfit_server.errors import ErrorType


__all__ = [
    'introduction'
]


_TEXT = """\
This server works on a workspace: a folder with GBKFIT projects. A
project has pieces (galaxies, observations, setups, ...), files of data,
and runs. A run is one fit of a setup. With this API, a client reads and
changes projects, starts and follows runs, and gets models, results and
pictures.

## Token

Every request needs the token of the server, in the header
`Authorization: Bearer <token>`. A link or an `EventSource` cannot send
headers. Add the token to the query instead: `?token=<token>`.

## Names

- A run, a preparation and a render each have an `id`. Other shapes and
  paths call it `run_id`, `preparation_id` or `render_id`. The id of a
  run is the path of its folder, e.g. `study/runs/thin/2`.
- A project is named by the path of its folder. A piece is named by its
  `folder` (e.g. `galaxies`) and its `name`. A file is named by its path,
  in the field `file`.
- `observation_index` and `galaxy_index` are positions in the list of
  observations or galaxies of a setup. They start from 0.
- A name in a path of this API can contain slashes, e.g. the galaxy
  `dwarfs/ddo154` or the id of a run. Send a slash as it is or as `%2F`.
- If the workspace is itself a project, the path of the project is `.`.
  Send the dot as `%2E`, because clients remove a dot from a path.

## Files

- The path of a file or a folder is relative to the workspace. In the
  options of a piece, a path is relative to the project.
- The API lists, writes and deletes only files in the workspace. It
  follows a link that is in the workspace. It refuses a path that leaves
  the workspace with `..`.
- The API reads files of data anywhere on the machine. The path of such
  a file can also be absolute, or start with `~`.

## Errors

The body of an error is an `ErrorInfo` (`application/problem+json`, RFC
9457). Show its `detail` to people. In a program, tell errors apart by
their `type`:

| `type` | status | when |
|---|---|---|
{errors}

A request can name something that does not exist. If it is the project,
the piece, the run or the file that the request is about, the error is
`not-found`. If the name is in the options of a piece, the error is
`invalid`, and `problems` has the path of the option.

## Revisions

- A project, a piece and the notes of a project have a `revision`, which
  changes whenever their content changes. The answer has the revision in
  the header `ETag` too.
- A request that changes a piece or notes needs the header `If-Match`
  with the revision that the client read, with or without quotes. With
  `*`, the request makes the change whatever the revision is.
- If the revision is no longer the same, the error is `changed`: another
  client has changed the piece. Read the piece again, and make the
  change to what you read.

## Arrays

An answer of the type `application/vnd.gbkfit.arrays` has three parts:

1. The length of the header: 4 bytes, an unsigned integer,
   little-endian.
2. The header, as JSON. Each operation names the shape of its header.
   The header ends with spaces, so that the values start at a multiple
   of 8 bytes.
3. The values of the arrays. The field `arrays` of the header gives the
   `name`, the `shape` and the `offset` of each array. The offset counts
   the bytes from the end of the header. All values have the type
   `dtype` of the header. They are in C order: the index along the last
   axis changes fastest.

## Conventions

- **Positions** are in arcsec from the reference pixel, x to the west
  and y to the north. The reference pixel can be outside the image.
- **Pixels and channels** count from 0. If a file has east to the right
  or velocities that decrease, the server flips the axis as it reads the
  file. Pixels and channels count along the flipped axis.
- **Position angles** are in degrees, from north through east. The
  position angle of a disk is that of its receding side.
- **Velocities** are in km/s. The channels of an evaluation, of an
  observation and of a file have a `convention`, a `rest` and a `frame`.
  A systemic velocity is in the same frame, but always in the
  relativistic convention.
- **Errors of a fit** have the shape `FitError`. An error from the
  covariance is first computed for independent pixels (`unscaled`). If
  `counts_beam`, it is multiplied by the square root of the number of
  pixels in a beam. If `is_scaled`, it is multiplied by the square root
  of the reduced chi-square. An error from a posterior or a bootstrap is
  the scatter of the samples.
- **Datasets** are checked in two steps. `/descriptions/dataset` reads
  only the headers of the files. It tells whether the files fit
  together, and which files cannot be read. `/dataset-checks` does the
  same for all datasets of a project. `/descriptions/dataset-values`
  reads the values of one dataset and checks them.
- **Curves** give a quantity at radii from the centre of a galaxy. The
  `family` of a curve tells the quantity:

| `family` | of | quantity |
|---|---|---|
| `rotation` | a component | the speed of rotation |
| `speed` | a component | the speed along a `direction` |
| `dispersion` | a component | the velocity dispersion |
| `density` | a component | the surface density, face-on |
| `orientation` | a component | the angle that `direction` names: `posa` \
or `incl` |
| `vcirc` | the whole mass | the circular velocity, in the gravity of \
the galaxy |
| `vcirc` | a part of the mass | the circular velocity of this part \
alone, in Newtonian gravity; negative if the part pulls outwards |
| `vnewton` | the whole mass | the circular velocity, in Newtonian \
gravity |
| `mass` | the whole mass, or a part | the mass within the radius |
| `slope` | the whole mass, or a part | the slope of the density, \
d ln rho / d ln r |

## Changes within `v1`

- New operations, new fields in answers, new types of events, and new
  values of fields such as `state` and `kind` can appear at any time. A
  client must ignore what it does not know.
- Names, types and meanings that exist stay the same. A request that is
  valid now stays valid.
"""


def introduction(
        errors: Mapping[ErrorType, tuple[HTTPStatus, str]]) -> str:
    """
    Return the introduction, in Markdown.

    Parameters
    ----------
    errors : Mapping
        The HTTP status of each type of error, and when the server
        answers with the error.
    """
    return _TEXT.format(errors='\n'.join(
        f'| `{type_}` | {status.value} | {meaning} |'
        for type_, (status, meaning) in errors.items()))
