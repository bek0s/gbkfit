"""
The devices of this machine that evaluate models: its processor, and its
graphics cards that the library can use (see devices), each with the
driver of the library that uses it, for a fit to run on (the section
'driver' of its recipe) and for the pictures of the pages.
"""

import dataclasses
import subprocess
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel

from gbkfit.config import missing_modules
from gbkfit.driver import DriverCuda, DriverHost


__all__ = [
    'Device',
    'DeviceInfo',
    'devices'
]


class DeviceInfo(BaseModel):
    """
    A device of the machine of the server that evaluates models: the
    configuration of its driver (the section 'driver' of a setup that
    runs on it), its name, and of a graphics card, its memory and how
    much of it is free (bytes; null if not known).
    """
    driver: dict[str, Any]
    name: str
    memory: int | None
    free: int | None


@dataclasses.dataclass
class Device:
    """
    A device: the configuration of its driver (e.g. {'type': 'cuda',
    'device': 0}), its name, and of a graphics card, its memory and how
    much of it is free (bytes; None if not known).
    """
    driver: dict[str, Any]
    name: str
    memory: int | None = None
    free: int | None = None


def devices() -> list[Device]:
    """
    Return the devices of this machine: its processor, then its graphics
    cards, as CUDA numbers them, if the library is built for them and
    CuPy is installed.
    """
    return [Device(dict(type=DriverHost.type()), 'Processor'), *_cards()]


def _cards() -> list[Device]:
    """
    Return the graphics cards that CUDA can use. No context of CUDA is
    made on them, which would take memory of theirs: their free memory
    is that of nvidia-smi.
    """
    if missing_modules(DriverCuda):
        return []
    import cupy  # pyright: ignore[reportMissingImports]
    runtime = cupy.cuda.runtime
    try:
        count = runtime.getDeviceCount()
    except runtime.CUDARuntimeError:  # No card, or no driver of them
        return []
    free = _free_memory()
    cards = []
    for number in range(count):
        about = runtime.getDeviceProperties(number)
        cards.append(Device(
            dict(type=DriverCuda.type(), device=number),
            about['name'].decode(), about['totalGlobalMem'],
            free.get(_bus(about))))
    return cards


def _bus(about: Mapping[str, Any]) -> tuple[int, int, int]:
    """
    Return where a card is on the PCI bus, of its properties of CUDA.
    """
    return about['pciDomainID'], about['pciBusID'], about['pciDeviceID']


def _free_memory() -> dict[tuple[int, int, int], int]:
    """
    Return the free memory of the cards of nvidia-smi (bytes), by where
    they are on the PCI bus: it numbers them otherwise than CUDA. Of no
    card if it cannot be run.
    """
    try:
        text = subprocess.run(
            ['nvidia-smi', '--query-gpu=pci.bus_id,memory.free',
             '--format=csv,noheader,nounits'],
            capture_output=True, text=True, check=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    free = {}
    for line in text.splitlines():
        bus, mebibytes = line.split(',')
        # (e.g. 00000000:01:00.0: domain, bus, device and function)
        domain, number, device = bus.split('.')[0].split(':')
        if mebibytes.strip().isdigit():
            free[int(domain, 16), int(number, 16), int(device, 16)] = \
                int(mebibytes) * 2**20
    return free
