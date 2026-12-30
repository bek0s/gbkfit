"""The messages between the server and its workers."""

import io

import numpy as np
import pytest

from gbkfit_server.processes import messages


def test_the_bytes_of_arrays_are_beside_the_pickle():
    cube = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    message = dict(cube=cube, turned=cube.T, thinned=cube[:, ::2], none=None)
    head, pickled, *arrays = messages.encode(message)
    # An array whose memory is not contiguous is sent as a copy
    assert [len(array) for array in arrays[:2]] == [cube.nbytes] * 2
    assert len(pickled) < 1000
    stream = io.BytesIO(b''.join([head, pickled, *arrays]) * 2)
    for _ in range(2):
        read = messages.read(stream)
        assert read.keys() == message.keys()
        for name in ('cube', 'turned', 'thinned'):
            np.testing.assert_array_equal(read[name], message[name])
        assert not read['cube'].flags.writeable
    with pytest.raises(EOFError):
        messages.read(stream)
