"""
The devices of this machine that can evaluate models: the processor, and
the graphics cards that the library can use. Fits run on them, and they
draw the pictures of the pages.
"""

import subprocess
from collections.abc import Mapping
from typing import Any

from gbkfit.config import missing_modules
from gbkfit.driver import DriverCuda
from gbkfit_server.errors import Invalid
from gbkfit_server.model import (
    DEFAULT_CARD,
    CardDriver,
    DeviceDriver,
    Model,
    OptionPath,
    Problem,
    ProcessorDriver,
)


__all__ = [
    'Device',
    'Memory',
    'check_device',
    'find_cards',
    'find_devices'
]


class Memory(Model):
    """The memory of a graphics card (bytes)."""
    total: int
    free: int | None
    """The memory that is free now; null if it is not known."""


class Device(Model):
    """
    A device of the machine of the server that can evaluate models.
    """
    name: str
    driver: DeviceDriver
    """The section `driver` of a setup whose fits run on the device."""
    memory: Memory | None
    """null for the processor."""
    is_default: bool
    """
    Whether this device draws the previews of a user who has not chosen
    a device (see the preference `pictures`).
    """


def find_devices() -> tuple[Device, ...]:
    """
    Return the devices of this machine: the processor, then the graphics
    cards in the order of CUDA. Without a library that is built for
    CUDA, or without CuPy, there are no graphics cards.
    """
    cards = find_cards()
    processor = Device(
        name='Processor', driver=ProcessorDriver(type='host'), memory=None,
        is_default=not any(card.is_default for card in cards))
    return processor, *cards


def check_device(driver: DeviceDriver, path: OptionPath) -> None:
    """
    Check that this machine has the device of a driver.

    Parameters
    ----------
    driver : ProcessorDriver or CardDriver
        The driver.
    path : tuple
        The path of the driver in the request, for the problem.

    Raises
    ------
    Invalid
        If the machine does not have the device.
    """
    if isinstance(driver, CardDriver) \
            and driver not in (card.driver for card in find_cards()):
        message = f"no graphics card {driver.device} that can be used"
        raise Invalid(message, (Problem(
            severity='error', path=(*path, 'device'), message=message),))


def find_cards() -> list[Device]:
    """
    Return the graphics cards that CUDA can use.

    CUDA tells the free memory of a card only to a program that has a
    context on it, and a context takes memory of the card itself. So the
    free memory comes from nvidia-smi.
    """
    if missing_modules(DriverCuda):
        return []
    import cupy  # pyright: ignore[reportMissingImports]
    runtime = cupy.cuda.runtime
    try:
        count = runtime.getDeviceCount()
    except runtime.CUDARuntimeError:  # No card, or no NVIDIA driver
        return []
    free = _free_memory()
    cards = []
    for number in range(count):
        about = runtime.getDeviceProperties(number)
        driver = CardDriver(type='cuda', device=number)
        cards.append(Device(
            name=about['name'].decode(), driver=driver,
            is_default=driver == DEFAULT_CARD,
            memory=Memory(
                total=about['totalGlobalMem'], free=free.get(_bus(about)))))
    return cards


def _bus(about: Mapping[str, Any]) -> tuple[int, int, int]:
    """
    Return the place of a card on the PCI bus, from the properties that
    CUDA gives.
    """
    return about['pciDomainID'], about['pciBusID'], about['pciDeviceID']


def _free_memory() -> dict[tuple[int, int, int], int]:
    """
    Return the free memory of each card (bytes), by the place of the
    card on the PCI bus. nvidia-smi and CUDA number the cards
    differently, but give the same places. The result is empty if
    nvidia-smi cannot be run.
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
        # For example 00000000:01:00.0: domain, bus, device, function
        domain, number, device = bus.split('.')[0].split(':')
        if mebibytes.strip().isdigit():
            free[int(domain, 16), int(number, 16), int(device, 16)] = \
                int(mebibytes) * 2**20
    return free
