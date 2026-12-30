"""
The parts of the paths of routes that can contain slashes. Each part has
a pattern of its own, so that /runs/{run_id}/stop is not read as a run
with the name 'stop'.
"""

from starlette.convertors import StringConvertor, register_url_convertor


__all__ = [
    'RUN'
]


class _RunConvertor(StringConvertor):
    """
    The id of a run: the path of the folder of the run in the workspace,
    which ends with the number of the run.
    """
    regex = r'(?:.+/)?runs/.+/[0-9]+'


register_url_convertor('run', _RunConvertor())
RUN = '{run_id:run}'
