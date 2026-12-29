"""The results of the fits, as the library writes them."""

import json
from pathlib import Path
from typing import Any

import gbkfit.outputs


__all__ = [
    'read_result'
]


def read_result(run: gbkfit.outputs.Run) -> dict[str, Any] | None:
    """
    Read the result of a run as the library writes it; None if it has
    none, or one without a solution.

    Raises
    ------
    OSError, ValueError
        If it cannot be read.
    """
    if not run.products('fit_result'):
        return None
    filename = run.filename(run.product('fit_result'))
    text = Path(filename).read_text(encoding='utf-8')
    try:
        result = json.loads(text)
    except ValueError as e:
        raise ValueError(f"its result cannot be read: {e}") from e
    return result if result['solutions'] else None
