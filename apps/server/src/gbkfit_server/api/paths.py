"""
The names in the paths of the routes that can have slashes, each of a
form of its own: so /runs/{run_id}/stop is not a run called 'stop'.
"""

from starlette.convertors import StringConvertor, register_url_convertor


__all__ = [
    'RUN'
]


class _RunConvertor(StringConvertor):
    """A run: its folder in the workspace, which ends in its number."""
    regex = r'(?:.+/)?runs/.+/[0-9]+'


register_url_convertor('run', _RunConvertor())
RUN = '{run_id:run}'
