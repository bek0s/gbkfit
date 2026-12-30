"""Responses with arrays (see gbkfit_server.arrays)."""

import json

import numpy as np

from gbkfit_server.arrays import Arrays, ByteArrays, encode_arrays


class Named(Arrays):
    """A header whose length depends on the name."""
    name: str


def test_the_arrays_start_at_a_multiple_of_8_bytes_whatever_is_said():
    for length in range(9):
        answer = encode_arrays(Named(name='é' * length), dict(a=np.ones(3)))
        start = 4 + int.from_bytes(answer[:4], 'little')
        assert start % 8 == 0
        assert json.loads(answer[4:start])['name'] == 'é' * length
        assert len(answer) == start + 3 * 4


def test_arrays_of_any_type_and_order_are_sent_as_the_header_says():
    turned = np.arange(6, dtype=float).reshape(2, 3).T
    answer = encode_arrays(Arrays(), dict(
        empty=np.ones((0, 4)), turned=turned, last=np.full(1, np.nan)))
    start = 4 + int.from_bytes(answer[:4], 'little')
    header = json.loads(answer[4:start])
    assert header == dict(dtype='<f4', arrays=[
        dict(name='empty', shape=[0, 4], offset=0),
        dict(name='turned', shape=[3, 2], offset=0),
        dict(name='last', shape=[1], offset=24)])
    values = np.frombuffer(answer, '<f4', offset=start)
    np.testing.assert_array_equal(values, [0, 3, 1, 4, 2, 5, np.nan])


def test_arrays_of_bytes_are_sent_as_they_are():
    values = np.arange(250, 256, dtype=np.uint8).reshape(2, 3)
    answer = encode_arrays(ByteArrays(), dict(light=values))
    start = 4 + int.from_bytes(answer[:4], 'little')
    header = json.loads(answer[4:start])
    assert header == dict(dtype='|u1', arrays=[
        dict(name='light', shape=[2, 3], offset=0)])
    assert answer[start:] == values.tobytes()
