"""The cubes that are kept in memory for their views (see CubeStore)."""

import dataclasses
import time
from collections.abc import Awaitable, Callable

from gbkfit_server.shared_work import Gone, SharedWork

from .cubes import Cubes


__all__ = [
    'CubeStore'
]


# The most cubes of one model that are kept, each of other values
_OF_A_MODEL = 4


@dataclasses.dataclass
class _Kept:
    """
    Cubes kept, the model that they are of, and when they were last used
    (time.monotonic).
    """
    cubes: Cubes
    model: str
    used: float


class CubeStore:
    """
    Cubes kept in memory by what they are of, as long as the files that
    they were made of are as they were: those last used, as many as fit
    in a number of bytes, all told, until they are released
    (see release). Those used longest ago lose what was measured of them
    first, then they go; the last ones stay, whatever their size. Of a
    model whose values change all the time, only the last few stay.

    Parameters
    ----------
    nbytes : int
        The most bytes.
    """

    def __init__(self, nbytes: int):
        self._nbytes = nbytes
        # In the order they were last used
        self._kept: dict[str, _Kept] = {}
        self._made = SharedWork[Cubes]()

    def has(self, key: str) -> bool:
        """Check whether cubes are kept, as their files are now."""
        kept = self._kept.get(key)
        return kept is not None and kept.cubes.files.are_current()

    async def get(
            self, key: str, make: Callable[[Gone], Awaitable[Cubes]],
            gone: Gone, model: str | None = None
    ) -> Cubes:
        """
        Return cubes: those kept, or else made, once for all that ask
        for them at the same time.

        Parameters
        ----------
        key : str
            What they are of.
        make : Callable
            What makes them, given what waits until no client is left.
        gone : Gone
            What waits until the client goes away.
        model : str, optional
            The model that they are of, at whatever values; None: they
            are of nothing that has values.

        Raises
        ------
        Cancelled
            If the client goes away before they are made.
        """
        while (kept := self._kept.pop(key, None)) is None \
                or not kept.cubes.files.are_current():
            # Those that another client asked for before can be of files
            # that changed since
            is_shared = self._made.is_running(key)
            cubes = await self._made.result(key, make, gone)
            if not is_shared or cubes.files.are_current():
                kept = _Kept(cubes, model or key, 0)
                break
        kept.used = time.monotonic()
        self._kept[key] = kept
        self._trim(kept.model)
        return kept.cubes

    def release(self, unused: float) -> None:
        """Drop the cubes that were not used for a time (s)."""
        before = time.monotonic() - unused
        self._kept = {
            key: kept for key, kept in self._kept.items()
            if kept.used > before}

    def _trim(self, model: str) -> None:
        """
        Drop what was used longest ago: of a model, until a few are
        left, and of all until the rest fits.
        """
        of_model = [
            key for key, kept in self._kept.items() if kept.model == model]
        for key in of_model[:-_OF_A_MODEL]:
            del self._kept[key]
        while sum(
                kept.cubes.nbytes() for kept in self._kept.values()
        ) > self._nbytes:
            oldest = next(iter(self._kept))
            if self._kept[oldest].cubes.forget_measure():
                continue
            if len(self._kept) == 1:
                return
            del self._kept[oldest]
