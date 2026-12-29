"""
The contract of the API (openapi.json), from which clients are written:
its operations have the names of the functions of their routes.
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


# How the token is given (see security): in one of two ways
_SCHEMES = dict(
    header=dict(type='http', scheme='bearer'),
    query={'type': 'apiKey', 'in': 'query', 'name': 'token'})
_SECURITY = [{name: []} for name in _SCHEMES]

# The schema of the bytes of a file, sent or answered
BINARY: dict[str, Any] = dict(type='string', format='binary')


def contract_of(app: FastAPI, root: str) -> dict[str, Any]:
    """
    Return the schema of the API of an app, whose paths are under the
    path of the API, its root: in their order, whatever that of the
    routes, and with the answers as they are given; and with what it
    says of all of them.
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
        # It can have more fields one day
        if schemas[name].get('additionalProperties') is False:
            del schemas[name]['additionalProperties']
    return contract | dict(
        info=contract['info'] | dict(
            description=introduction(ERROR_TYPES)),
        servers=[dict(url=root)], paths=paths, security=_SECURITY,
        components=dict(schemas=schemas, securitySchemes=_SCHEMES))


def _answered(
        paths: dict[str, Any], schemas: dict[str, Any]) -> set[str]:
    """Return the names of the schemas that no request has."""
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
    """Yield the names of the schemas in a part of a contract."""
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
    Correct what the framework says of the answers of an operation: that
    one of arrays is a text, beside its header; the schema of each event
    of a stream, which OpenAPI 3.1 has no place for; and that an error
    is of the type of the answer of the route.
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
