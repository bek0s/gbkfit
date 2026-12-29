"""The answers of arrays, read as a client reads them."""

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
