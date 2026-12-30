"""
The folders that contain the pieces of a project: those of the library
(see gbkfit.project) and those of the Studio.
"""

from typing import Annotated

import gbkfit.project
from gbkfit_server.model import OneOf


__all__ = [
    'PIECE_FOLDERS',
    'STUDIO_PIECES',
    'VALUED',
    'PieceFolder'
]


# The folders of the pieces that only the Studio knows, not the library.
# A comparison shows the results of fits side by side. It has one
# option, 'runs', with the folders of the runs relative to the project,
# e.g. 'runs/disk/2'.
STUDIO_PIECES = ('comparisons',)

# The folders of the pieces that have parameter values. The values are
# in the piece of the same name in the folder params, e.g.
# params/disk.yaml for galaxies/disk.yaml. Both files are written,
# renamed and deleted together.
VALUED = ('galaxies', 'lenses')

PIECE_FOLDERS = (*gbkfit.project.FOLDERS, *STUDIO_PIECES)

# The name of such a folder, as a type of the contract
type PieceFolder = Annotated[str, OneOf(PIECE_FOLDERS)]
