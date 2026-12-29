"""
What the contract says of the whole API, before its operations: that
which a client needs to know once, a section for each.
"""

from collections.abc import Mapping
from http import HTTPStatus

from gbkfit_server.errors import ErrorType


__all__ = [
    'introduction'
]


_TEXT = """\
What a folder of projects has, for its clients: the pieces of models,
the data, the setups and their runs, and pictures of all of them.

## Token

Every request has the token of the server in its header:
`Authorization: Bearer <token>`. What cannot send headers (a link, an
`EventSource`) has it in its query: `?token=<token>`.

## Names in paths

- A name can have slashes: that of the galaxy `dwarfs/ddo154`, or of the
  run `study/runs/thin/2`. Each is sent as it is or as `%2F`.
- A workspace that is itself a project is the project `.`. It is sent as
  `%2E`: clients drop a dot from a path.

## Files

- The path of a file or a folder is relative to the workspace; in the
  options of a piece, to its project.
- What is listed, written or deleted is in the workspace, by its path: a
  link there is followed, and `..` out of it is refused.
- A file of data is read wherever it is: its path can be absolute too, or
  start with `~`.

## Errors

An error is an `ErrorInfo` (`application/problem+json`, RFC 9457). Its
`detail` is for people; programs tell errors by their `type`:

| `type` | status | |
|---|---|---|
{errors}

What a request is about and is not there is `not-found`. What its
options name and is not there is `invalid`, with the path of the option
in `problems`.

## Revisions

- A piece, the notes of a project and a project have a `revision`, which
  their answers have as `ETag` too.
- A change of a piece or of notes says which one it is of: `If-Match`,
  with the revision, in quotes or not, or `*` for whatever is there.
- It is `changed` if there is another by then: read it again, and make
  the change of that.

## Arrays

An answer of `application/vnd.gbkfit.arrays` has, in this order:

1. 4 bytes: the length of the header (an unsigned integer,
   little-endian);
2. the header, as JSON: the shape that the operation names. Spaces fill
   it, so that the values start at a multiple of 8 bytes;
3. the values of its `arrays`, all of its `dtype`, in C order (the last
   axis of `shape` varies first). Those of each start `offset` bytes
   after the header.

## What can change

- There can be more in `v1`, at any time: operations, fields of answers,
  types of events, and words where an answer has one of some (states,
  kinds). A client passes over what it does not know.
- What there is stays: names, types and meanings. A request that is
  taken now is taken later.
"""


def introduction(
        errors: Mapping[ErrorType, tuple[HTTPStatus, str]]) -> str:
    """
    Return the text, in Markdown.

    Parameters
    ----------
    errors : Mapping
        The status of each type of errors, and when it is answered.
    """
    return _TEXT.format(errors='\n'.join(
        f'| `{type_}` | {status.value} | {meaning} |'
        for type_, (status, meaning) in errors.items()))
