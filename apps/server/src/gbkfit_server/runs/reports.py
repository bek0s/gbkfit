"""
The reports of the progress of the runs, as they are written (lines of
JSON; see gbkfit.tasks.fit).
"""

import contextlib
import json
from typing import Any, BinaryIO


__all__ = [
    'ReportFile'
]


class ReportFile:
    """
    The file of the reports of a run, read as it grows. A run that goes
    on writes it anew.

    Parameters
    ----------
    filename : str
        The file, which need not be there yet.
    """

    def __init__(self, filename: str):
        self._filename = filename
        # Where the reports not read yet start: after the end of a line
        self._offset = 0

    def latest(self) -> dict[str, Any] | None:
        """
        Return the last report written since the last call, None without
        a new one.
        """
        try:
            with open(self._filename, 'rb') as file:
                if not self._is_at_line(file):
                    self._offset = 0
                file.seek(self._offset)
                # The last line can be half written
                lines, end, _ = file.read().rpartition(b'\n')
        except OSError:
            return None
        self._offset += len(lines) + len(end)
        # A line can be cut short, e.g. of a full disk
        with contextlib.suppress(ValueError):
            return json.loads(lines.rpartition(b'\n')[2])
        return None

    def _is_at_line(self, file: BinaryIO) -> bool:
        """
        Return whether a line starts where the reports not read yet do:
        not in a file written anew since, shorter or longer.
        """
        if self._offset == 0:
            return True
        file.seek(self._offset - 1)
        return file.read(1) == b'\n'
