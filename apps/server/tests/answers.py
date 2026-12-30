"""
Requests to the API and the contents of its responses, as a client reads
them.
"""

import json

import numpy as np


def read_arrays(response):
    """
    Return the header of a response with arrays, and its arrays by name.
    """
    assert response.status_code == 200, response.text
    assert response.headers['content-type'] == 'application/vnd.gbkfit.arrays'
    start = 4 + int.from_bytes(response.content[:4], 'little')
    header = json.loads(response.content[4:start])
    return header, {
        entry['name']: np.frombuffer(
            response.content, header['dtype'],
            int(np.prod(entry['shape'])), start + entry['offset']
        ).reshape(entry['shape']) for entry in header['arrays']}


def described(client, kind, content, **more):
    """
    Return the description of a piece of the project 'study'. `content`
    is the options of the piece, or its name if the piece is saved.
    """
    response = client.post(f'/api/v1/descriptions/{kind}', json=dict(
        project='study', content=content) | more)
    assert response.status_code == 200, response.text
    return response.json()


def rendered(client, kind, content, **more):
    """
    Return the response to a render of a piece of the project 'study'.
    `content` is the options of the piece, or its name if the piece is
    saved.
    """
    return client.post(f'/api/v1/renders/{kind}', json=dict(
        project='study', content=content) | more)


def names_in(project, folder):
    """Return the names of the pieces in a folder of a project."""
    return [
        piece['name'] for piece in project['pieces']
        if piece['folder'] == folder]


def evaluated(client, of, *views):
    """Return an evaluation with views, and the arrays of the views."""
    return read_arrays(client.post(
        '/api/v1/evaluations', json=dict(of=of, views=views)))


def viewed(client, of, *views):
    """
    Return views of a model or of data, and the arrays of the views.
    """
    header, arrays = read_arrays(client.post(
        '/api/v1/views', json=dict(of=of, views=views)))
    return header['views'], arrays
