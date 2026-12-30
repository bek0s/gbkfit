"""
The audit of the themes of the Studio. It measures the colours of a
theme in both schemes (see colours), and compares each measure with a
floor or a ceiling:

- Text is legible on every surface: the window, the fields, the panels,
  raised controls and a selection. The two main texts differ enough from
  the surfaces in lightness. The quietest text, the accent and the
  states as text, and the text on filled controls have a contrast of at
  least 4.5:1, the minimum of WCAG for text. The main text also has a
  highest contrast, because very light text on a dark background blurs.
- The accent and the states differ from each other at a glance, as text
  and as fills, and also with red or green colour blindness.
- A selection can be seen on a panel, and differs from a hovered row.
- The surfaces differ from each other in visible steps. They have little
  colour, and no window is black.
- The colours of the roles of components (their tags) are legible as
  text. They differ from the accent, from the states and from each
  other. The colour of lines must differ more than the others, because
  it is a hue as well.
- The colours that tell things apart, e.g. curves (cat1 to cat6), have a
  lightness and a chroma at which a mark reads as a colour. Neighbours
  differ from each other, also with colour blindness. Their contrast
  with the panel is at least 3:1, the minimum of WCAG for marks.
- The lightness of the sequential ramp rises or falls at every step and
  spans most of the range. The colour changes about evenly. The low end
  differs from the window, so that the edge of a map can be seen.
- The diverging ramp has a grey middle. The lightness changes steadily
  away from the middle, and by the same amount in both arms.

The published colour maps are even in CAM02-UCS, the colour space that
their authors use. In OKLab, which is used here, their steps of colour
differ by up to about 2.6 times, and the arms of the diverging maps by
up to about 0.09 in lightness. The limits for the ramps allow this, and
still catch a bad ramp.

Two more findings have no limits: how far the hue of the accent is from
the hue of the greys, and how many times more chroma it has.
"""

import dataclasses
import itertools
import math
import re
from typing import Any

from .colours import (
    blind_difference, contrast, difference, lch, lightness, over)


__all__ = [
    'Finding',
    'audit'
]


SURFACES = ('bg', 'field', 'panel', 'panel2', 'raise')

# The names of the accent and the states as fills, as marks and as text
#
# PAIRS has the floors of the difference of each pair: with normal
# vision, and with colour blindness. A difference of 10 is clear at a
# glance. The accent and the warning, and the warning and the error, are
# easy to confuse, so their floor is 12. The floors with colour
# blindness are low, because a colour is never the only sign of a state:
# a state also has a sign and words (WCAG 1.4.1). The lowest are for a
# warm accent, e.g. amber, which always looks like a warning to the
# colour blind.
ROLES = (
    dict(accent='accent-fill', ok='ok-fill', warn='warn-fill', err='err-fill'),
    dict(accent='accent', ok='ok-fill', warn='warn-fill', err='err-fill'),
    dict(accent='accent-text', ok='ok', warn='warn', err='err'))
PAIRS = (
    ('accent', 'warn', 12, 2.5),
    ('warn', 'err', 12, 4),
    ('ok', 'err', 12, 4),
    ('ok', 'warn', 10, 3),
    ('accent', 'err', 10, 3),
    ('accent', 'ok', 8, 2))

# The roles of the components; their colours are the tokens role-<name>.
# Lines have a hue, a continuum and dust have greys.
ROLE_NAMES = ('line', 'continuum', 'dust')


@dataclasses.dataclass
class Finding:
    """
    A measure of a scheme of a theme, with its floor or its ceiling.
    """
    theme: str
    scheme: str
    check: str
    value: float
    floor: float | None = None
    ceiling: float | None = None

    @property
    def passed(self) -> bool:
        return (self.floor is None or self.value >= self.floor - 1e-9) \
            and (self.ceiling is None or self.value <= self.ceiling + 1e-9)

    def __str__(self) -> str:
        bound = f'at least {self.floor}' if self.floor is not None \
            else f'at most {self.ceiling}'
        return f'{self.theme}, {self.scheme}: {self.check} = ' \
            f'{self.value:.3f} ({bound})'


def audit(theme: dict[str, Any]) -> list[Finding]:
    """Return the findings of both schemes of a theme."""
    return [*_audit(theme, 'dark'), *_audit(theme, 'light')]


def _selected(s: dict[str, str]) -> str:
    # The colour of a selection on a panel
    red, green, blue, opacity = re.fullmatch(
        r'rgba\((\d+), (\d+), (\d+), ([\d.]+)\)', s['sel']).groups()
    colour = f'#{int(red):02x}{int(green):02x}{int(blue):02x}'
    return over(s['panel'], colour, float(opacity))


def _audit(theme: dict[str, Any], kind: str) -> list[Finding]:
    s = theme[kind]
    findings = []

    def at(check, value, floor=None, ceiling=None):
        findings.append(
            Finding(theme['id'], kind, check, value, floor, ceiling))

    selected = _selected(s)
    surfaces = [s[name] for name in SURFACES] + [selected]

    def least(measure):
        return min(measure(surface) for surface in surfaces)

    def apart(colour):
        return least(lambda x: abs(lightness(colour) - lightness(x)))

    at('fg: lightness from the surfaces', apart(s['fg']), floor=0.61)
    at('fg2: lightness from the surfaces', apart(s['fg2']), floor=0.51)
    for name in ('muted', 'accent-text', 'ok', 'warn', 'err'):
        at(f'{name}: WCAG as text on the surfaces',
           least(lambda x: contrast(s[name], x)), floor=4.5)
    at('fg: WCAG on the window (not too sharp)',
       contrast(s['fg'], s['bg']), ceiling=16)
    # The fills of the states, and the accent as a mark. The fill of the
    # accent is left out: in some themes it is bright by day, and is
    # seen by its text and its shape.
    for name in ('accent', 'ok-fill', 'warn-fill', 'err-fill'):
        at(f'{name}: WCAG as a fill or mark on the surfaces',
           least(lambda x: contrast(s[name], x)), floor=3)

    # The text on filled controls, at rest and hovered. The text stays
    # the same, and the fill changes enough to be seen.
    at('text on the accent (a filled button)',
       contrast(s['on-accent'], s['accent-fill']), floor=4.5)
    at('text on the error (a filled button)',
       contrast(s['on-err'], s['err-fill']), floor=4.5)
    at('text on the accent, hovered',
       contrast(s['on-accent'], s['accent-hover']), floor=4.5)
    at('text on the error, hovered',
       contrast(s['on-err'], s['err-hover']), floor=4.5)
    at('accent, hovered: difference',
       difference(s['accent-hover'], s['accent-fill']), floor=3)
    at('error, hovered: difference',
       difference(s['err-hover'], s['err-fill']), floor=3)
    at('text on the warning (a badge)',
       contrast(s['on-warn'], s['warn-fill']), floor=4.5)

    # The states look like colours, not like greys
    at('states: least chroma', min(lch(s[name])[1] for name in (
        'ok', 'warn', 'err', 'ok-fill', 'warn-fill', 'err-fill')),
        floor=0.08)

    # The accent and the states differ, as fills, as marks and as text
    for role in ROLES:
        for a, b, glance, blind in PAIRS:
            x, y = role[a], role[b]
            at(f'{x} / {y}: difference', difference(s[x], s[y]),
               floor=glance)
            at(f'{x} / {y}: difference, colour blind',
               blind_difference(s[x], s[y]), floor=blind)

    at('selection: difference from the panel',
       difference(selected, s['panel']), floor=6)
    at('selection: difference from a hovered row',
       difference(selected, s['panel2']), floor=3)

    def L(name):
        return lightness(s[name])

    at('panel apart from the window (lightness)',
       abs(L('panel') - L('bg')), floor=0.02)
    at('field apart from the panel (lightness)',
       abs(L('panel') - L('field')), floor=0.012)
    at('raised apart from the panel (lightness)',
       abs(L('raise') - L('panel')), floor=0.012)
    at('line on the panel (WCAG)', contrast(s['line'], s['panel']),
       floor=1.2)
    at('line2 (of fields) on the fields (WCAG)',
       contrast(s['line2'], s['field']), floor=1.5)
    at('tint of the surfaces (chroma)',
       max(lch(s[name])[1] for name in SURFACES),
       ceiling=0.035 if kind == 'dark' else 0.015)
    if kind == 'dark':
        at('window not black (lightness)', L('bg'), floor=0.15)
    else:
        at('panel not white (lightness)', L('panel'), ceiling=0.98)

    roles = {name: s[f'role-{name}'] for name in ROLE_NAMES}
    for name, colour in roles.items():
        at(f'role-{name}: WCAG as text on the surfaces',
           least(lambda x: contrast(colour, x)), floor=4.5)
        at(f'role-{name}: difference from the accent and the states',
           min(difference(colour, s[other]) for other in (
               'accent', 'accent-text', 'ok', 'warn', 'err')),
           floor=12 if name == 'line' else 8)
    for a, b in itertools.combinations(roles, 2):
        at(f'role-{a} / role-{b}: difference',
           difference(roles[a], roles[b]), floor=10)
        at(f'role-{a} / role-{b}: difference, colour blind',
           blind_difference(roles[a], roles[b]), floor=6)

    # The colours that tell things apart. The last is a neighbour of the
    # first, because the colours repeat.
    cats = [s[f'cat{i}'] for i in range(1, 7)]
    low, high = (0.48, 0.67) if kind == 'dark' else (0.43, 0.77)
    at('cats: least lightness', min(lightness(c) for c in cats), floor=low)
    at('cats: most lightness', max(lightness(c) for c in cats),
       ceiling=high)
    at('cats: least chroma', min(lch(c)[1] for c in cats), floor=0.1)
    neighbours = list(zip(cats, cats[1:] + cats[:1]))
    at('cats: neighbours, difference',
       min(difference(a, b) for a, b in neighbours), floor=15)
    at('cats: neighbours, difference, colour blind',
       min(blind_difference(a, b) for a, b in neighbours), floor=6)
    at('cats: WCAG on the panel',
       min(contrast(c, s['panel']) for c in cats), floor=3)

    # The ramps: seq0, seq1, ... and div0, div1, ...
    def steps(prefix):
        return [s[name] for name in s if re.fullmatch(prefix + r'\d+', name)]

    ramp = steps('seq')
    seq = [lightness(c) for c in ramp]
    rises = [(b - a) * (1 if kind == 'dark' else -1)
             for a, b in zip(seq, seq[1:])]
    changes = [difference(a, b) for a, b in zip(ramp, ramp[1:])]
    at('seq: steps of lightness, least', min(rises), floor=0.02)
    at('seq: lightness spanned', abs(seq[-1] - seq[0]), floor=0.6)
    at('seq: its low end apart from the window',
       difference(ramp[0], s['bg']), floor=4)
    at('seq: steps of colour, most over least',
       max(changes) / min(changes), ceiling=3)
    div = steps('div')
    middle = (len(div) - 1) // 2
    at('div: chroma of the middle', lch(div[middle])[1], ceiling=0.035)
    at('div: arms alike (lightness)', max(
        abs(lightness(div[i]) - lightness(div[-1 - i]))
        for i in range(middle)), ceiling=0.1)
    away = [abs(lightness(c) - lightness(div[middle])) for c in div]
    at('div: away from the middle, steadily', min(
        [away[i] - away[i + 1] for i in range(middle)]
        + [away[i + 1] - away[i] for i in range(middle, len(div) - 1)]),
        floor=0.015)

    # The accent beside the greys, for information
    _, accent_chroma, accent_hue = lch(s['accent'])
    _, panel_chroma, panel_hue = lch(s['panel'])
    findings.append(Finding(
        theme['id'], kind, 'accent / greys: hues apart (degrees)',
        abs((accent_hue - panel_hue + 540) % 360 - 180)))
    findings.append(Finding(
        theme['id'], kind, 'accent / greys: chroma, times',
        accent_chroma / panel_chroma if panel_chroma > 0.002 else math.inf))
    return findings
