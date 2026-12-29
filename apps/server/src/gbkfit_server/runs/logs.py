"""
The logs of the runs, which the tasks of the library write (see
gbkfit.tasks), read as they grow.
"""

import datetime
import re

from pydantic import NaiveDatetime

from gbkfit_server.model import Model


__all__ = [
    'Log',
    'LogLine',
    'read_log'
]


# The head of a line: its time, its process and thread, its level, and
# where in the code it is from
_HEAD = re.compile(
    r'(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+:([^:]*:[^:]*):'
    r'(DEBUG|INFO|WARNING|ERROR|CRITICAL):([^:]*:[^:]*:\d+):(.*)')


class LogLine(Model):
    """A message of a log, which can be of several lines."""
    time: NaiveDatetime | None
    """
    As the clock of the machine that ran it said; null: it goes on with
    the message before it, or is of no log.
    """
    level: str
    """E.g. 'warning'; empty without a time."""
    message: str
    source: str
    """The process, and the place in the code; empty without a time."""


class Log(Model):
    """The lines of a log, or those after some of it."""
    lines: tuple[LogLine, ...]
    end: int
    """What to ask for the lines after (see `after`)."""


def read_log(filename: str, after: int, is_growing: bool) -> Log:
    """
    Read a log.

    Parameters
    ----------
    filename : str
        Its file.
    after : int
        What was read of it before (see Log.end); 0: nothing.
    is_growing : bool
        Whether more can be written to it: the last line can then be
        half written, and is left for later.
    """
    with open(filename, 'rb') as file:
        file.seek(after)
        content = file.read()
    if is_growing:
        content = content[:content.rfind(b'\n') + 1]
    messages: list[list[str]] = []
    if content:
        text = content.decode(errors='replace').removesuffix('\n')
        for line in text.split('\n'):
            if not messages or _HEAD.fullmatch(line):
                messages.append([line])
            else:
                messages[-1].append(line)
    return Log(
        lines=tuple(_line_of('\n'.join(message)) for message in messages),
        end=after + len(content))


def _line_of(text: str) -> LogLine:
    """Return a message of a log, of its lines."""
    first, newline, rest = text.partition('\n')
    if (head := _HEAD.fullmatch(first)) is None:
        return LogLine(time=None, level='', message=text, source='')
    time, process, level, place, message = head.groups()
    return LogLine(
        time=datetime.datetime.fromisoformat(time), level=level.lower(),
        message=message + newline + rest, source=f'{process} · {place}')
