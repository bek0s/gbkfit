"""
The contract of the API (openapi.json), from which clients are written:
its operations have the names of the functions of their routes.
"""

from typing import Any

from fastapi import FastAPI

from .errors import PROBLEM_JSON


__all__ = [
    'contract_of'
]


def contract_of(app: FastAPI, root: str) -> dict[str, Any]:
    """
    Return the schema of the API of an app, whose paths are under the
    path of the API, its root: in their order, whatever that of the
    routes, and with the answers as they are given.
    """
    contract = FastAPI.openapi(app)
    paths = {}
    for path, operations in sorted(contract['paths'].items()):
        for operation in operations.values():
            _correct(operation['responses'])
        if path.startswith(root):
            paths[path.removeprefix(root)] = operations
        else:
            paths[path] = dict(servers=[dict(url='/')]) | operations
    return contract | dict(servers=[dict(url=root)], paths=paths)


def _correct(answers: dict[str, Any]) -> None:
    """
    Correct what the framework says of the answers of an operation: that
    one of arrays is a text, beside its header, and that an error is of
    the type of the answer of the route.
    """
    for answer in answers.values():
        for content in answer.get('content', {}).values():
            if '$ref' in content.get('schema', {}):
                content['schema'].pop('type', None)
    if (error := answers.get('default')) is not None:
        [content] = error['content'].values()
        error['content'] = {PROBLEM_JSON: content}
