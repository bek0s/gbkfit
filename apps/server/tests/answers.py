"""
What the answers of the API say: their arrays, read as a client reads
them, and the names of the pieces of a project.
"""

import json

import numpy as np


def read_arrays(response):
    """
    Return the header of an answer of arrays, and these by their names.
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
    Return what a client of the API is told of a piece of the project
    'study', of its options (or its name).
    """
    response = client.post(f'/api/v1/descriptions/{kind}', json=dict(
        project='study', content=content) | more)
    assert response.status_code == 200, response.text
    return response.json()


def rendered(client, kind, content, **more):
    """
    Return the answer to a client of the API that draws a piece of the
    project 'study', of its options (or its name).
    """
    return client.post(f'/api/v1/renders/{kind}', json=dict(
        project='study', content=content) | more)


def names_in(project, folder):
    """Return the names of the pieces of a folder, of a project."""
    return [
        piece['name'] for piece in project['pieces']
        if piece['folder'] == folder]


def evaluated(client, of, *views):
    """
    Return the evaluation of a subject by a client of the API, with its
    views, and their arrays.
    """
    return read_arrays(client.post(
        '/api/v1/evaluations', json=dict(of=of, views=views)))


def viewed(client, of, *views):
    """
    Return views of a model or of data by a client of the API, and their
    arrays.
    """
    header, arrays = read_arrays(client.post(
        '/api/v1/views', json=dict(of=of, views=views)))
    return header['views'], arrays
