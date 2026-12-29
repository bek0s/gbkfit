"""The folders of the pieces of a project."""

from typing import Annotated

import gbkfit.project
from gbkfit_server.model import OneOf


__all__ = [
    'PieceFolder'
]


# Those of the library, and that of the comparisons of runs
type PieceFolder = Annotated[
    str, OneOf((*gbkfit.project.FOLDERS, 'comparisons'))]
