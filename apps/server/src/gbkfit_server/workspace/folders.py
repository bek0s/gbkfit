"""
The folders of the pieces of a project: those that the library knows
(see gbkfit.project), and that of the pieces of the Studio.
"""

from typing import Annotated

import gbkfit.project
from gbkfit_server.model import OneOf


__all__ = [
    'PIECE_FOLDERS',
    'STUDIO_PIECES',
    'PieceFolder'
]


# The folders of the pieces of the Studio, which the library does not
# know and the workspace writes itself: comparisons, of the results of
# fits side by side (their options a dictionary: 'runs', the runs whose
# best fits they compare, by their folders relative to the project,
# e.g. 'runs/disk/2')
STUDIO_PIECES = ('comparisons',)

PIECE_FOLDERS = (*gbkfit.project.FOLDERS, *STUDIO_PIECES)

# One of them, in the contract
type PieceFolder = Annotated[str, OneOf(PIECE_FOLDERS)]
