"""
The contract of the API (openapi.json), from which clients can be
generated. Each operation has the name of the function of its route.
"""

from collections.abc import Iterator
from typing import Any

from fastapi import FastAPI

from .errors import ERROR_TYPES, PROBLEM_JSON
from .introduction import introduction


__all__ = [
    'BINARY',
    'contract_of'
]


# The two ways to send the token (see security)
_SCHEMES = dict(
    header=dict(type='http', scheme='bearer'),
    query={'type': 'apiKey', 'in': 'query', 'name': 'token'})
_SECURITY = [{name: []} for name in _SCHEMES]

# The schema of a body that is the bytes of a file
BINARY: dict[str, Any] = dict(type='string', format='binary')


def contract_of(app: FastAPI, root: str) -> dict[str, Any]:
    """
    Return the contract of the API of an app.

    The contract is the schema that FastAPI makes, with these changes:

    - The paths are sorted, and relative to the root of the API.
    - The responses are corrected (see _correct).
    - The shapes of answers allow fields that the contract does not
      list.
    - The introduction is added (see introduction).

    Parameters
    ----------
    app : FastAPI
        The app.
    root : str
        The path of the API in the app.
    """
    contract = FastAPI.openapi(app)
    paths = {
        path.removeprefix(root): operations
        for path, operations in sorted(contract['paths'].items())}
    for operations in paths.values():
        for operation in operations.values():
            _correct(operation['responses'])
    schemas = contract['components']['schemas']
    for name in _answered(paths, schemas):
        # A later version of the server can add fields to an answer
        if schemas[name].get('additionalProperties') is False:
            del schemas[name]['additionalProperties']
    return contract | dict(
        info=contract['info'] | dict(
            description=introduction(ERROR_TYPES)),
        servers=[dict(url=root)], paths=paths, security=_SECURITY,
        components=dict(schemas=schemas, securitySchemes=_SCHEMES))


def _answered(
        paths: dict[str, Any], schemas: dict[str, Any]) -> set[str]:
    """
    Return the names of the schemas that are only in answers, not in any
    request.
    """
    sent = set()
    found = [
        name for operations in paths.values()
        for operation in operations.values()
        for part in ('parameters', 'requestBody')
        for name in _names_in(operation.get(part))]
    while found:
        name = found.pop()
        if name not in sent:
            sent.add(name)
            found += _names_in(schemas[name])
    return schemas.keys() - sent


def _names_in(value: Any) -> Iterator[str]:
    """Yield the name of each schema that a part of a contract uses."""
    if isinstance(value, dict):
        for key, each in value.items():
            if key == '$ref':
                yield each.rpartition('/')[2]
            else:
                yield from _names_in(each)
    elif isinstance(value, list):
        for each in value:
            yield from _names_in(each)


def _correct(answers: dict[str, Any]) -> None:
    """
    Correct the responses of an operation, in place, where FastAPI
    describes them wrongly.

    - FastAPI says that the header of a response of arrays is a string,
      beside its schema. The string is removed.
    - FastAPI gives the events of a stream a schema of their own, which
      OpenAPI 3.1 does not know. The stream becomes a string.
    - FastAPI gives an error the media type of the successful response.
      The error gets the media type of RFC 9457.
    """
    for answer in answers.values():
        for content in answer.get('content', {}).values():
            if '$ref' in content.get('schema', {}):
                content['schema'].pop('type', None)
            if content.pop('itemSchema', None) is not None:
                content['schema'] = dict(type='string')
    if (error := answers.get('default')) is not None:
        [content] = error['content'].values()
        error['content'] = {PROBLEM_JSON: content}
