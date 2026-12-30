"""
Make, mix and measure colours with ColorAide. A colour is a text,
'#rrggbb'.

Colours are made in OKLCH, which has a lightness from 0 to 1, a chroma,
and a hue in degrees. Equal steps in OKLCH look equal. A colour that
sRGB cannot show gets less chroma, as in CSS.

The measures are the lightness (OKLab), the contrast of two colours
(WCAG 2), and the difference of two colours (OKLab, times 100). The
smallest difference that can be seen is about 2, and one of 15 is clear
at a glance. The difference can also be measured with colour blindness,
as simulated by Machado, Oliveira and Fernandes (2009) at full severity.
"""

import functools
import math
from collections.abc import Callable

from coloraide import Color


__all__ = [
    'blind_difference',
    'contrast',
    'difference',
    'lch',
    'lightness',
    'luminance',
    'mix',
    'oklch',
    'over',
    'see_through',
    'solve'
]


@functools.cache
def oklch(lightness_: float, chroma: float, hue: float) -> str:
    """Return a colour of OKLCH, with less chroma if sRGB needs it."""
    colour = Color('oklch', [lightness_, chroma, hue])
    colour.fit('srgb', method='oklch-chroma')
    return colour.convert('srgb').to_string(hex=True)


@functools.cache
def lch(colour: str) -> tuple[float, float, float]:
    """
    Return the lightness, chroma and hue of a colour. A grey has hue 0.
    """
    lightness_, chroma, hue = Color(colour).convert('oklch').coords()
    return lightness_, chroma, 0.0 if math.isnan(hue) else hue


def lightness(colour: str) -> float:
    """Return the lightness of a colour in OKLab."""
    return lch(colour)[0]


@functools.cache
def mix(start: str, end: str, fraction: float) -> str:
    """
    Return the colour at a fraction of the way between two (OKLab).
    """
    mixed = Color(start).mix(end, fraction, space='oklab')
    return mixed.convert('srgb').to_string(hex=True)


@functools.cache
def over(base: str, colour: str, opacity: float) -> str:
    """Return the colour that a transparent colour over a base gives."""
    return Color(base).mix(colour, opacity, space='srgb').to_string(hex=True)


def see_through(colour: str, opacity: float) -> str:
    """Return a colour with an opacity, as rgba() of CSS."""
    red, green, blue = (int(colour[i:i + 2], 16) for i in (1, 3, 5))
    return f'rgba({red}, {green}, {blue}, {opacity:g})'


@functools.cache
def luminance(colour: str) -> float:
    """Return the luminance of a colour (WCAG 2)."""
    return Color(colour).luminance()


@functools.cache
def contrast(first: str, second: str) -> float:
    """Return the contrast of two colours (WCAG 2), from 1 to 21."""
    return Color(first).contrast(second)


@functools.cache
def difference(first: str, second: str) -> float:
    """Return the difference of two colours (OKLab, times 100)."""
    return Color(first).delta_e(second, method='ok') * 100


@functools.cache
def _seen(colour: str, blindness: str) -> Color:
    return Color(colour).filter(blindness, method='machado')


@functools.cache
def blind_difference(first: str, second: str) -> float:
    """
    Return the difference of two colours with colour blindness: the
    smaller of the differences with red and with green blindness.
    """
    return min(
        _seen(first, kind).delta_e(_seen(second, kind), method='ok') * 100
        for kind in ('protan', 'deutan'))


def solve(start: float, end: float, meets: Callable[[float], bool]) -> float:
    """
    Return the first value on the way from `start` to `end` that meets a
    condition, found by bisection. The condition must hold from that
    value on to `end`. If it does not hold at `end`, return `end`.
    """
    if not meets(end):
        return end
    for _ in range(24):
        middle = (start + end) / 2
        if meets(middle):
            end = middle
        else:
            start = middle
    return end
