"""
Make the themes of the Studio from a few choices each (see CHOICES), and
the colour maps that a user can choose for maps (see MAPS).

A theme has a dark and a light scheme. A scheme is the colours of the
tokens in palette.ts (web/shared/design), which become CSS variables of
the page.

The lightness of a colour is not a choice. It is computed to reach a
target (see TARGETS) on every surface where the colour is shown. All
themes are then equally legible, by night and by day.
"""

import itertools
from collections.abc import Callable, Sequence
from typing import Any

import cmcrameri.cm  # noqa: F401 (the maps of Crameri, as cmc.*)
import cmocean  # noqa: F401 (the maps of cmocean, as cmo.*)
import matplotlib
import numpy as np
from coloraide import Color

from .colours import (
    blind_difference, contrast, difference, lch, lightness, luminance, mix,
    oklch, over, see_through, solve)


__all__ = [
    'CHOICES',
    'LINE_HUE',
    'MAPS',
    'TARGETS',
    'build',
    'maps'
]


# The number of colours of a ramp (seq0 to seq16, div0 to div16). The
# Studio interpolates between them. With 17 colours the result cannot be
# told from the original colour map.
STEPS = 17

# The colour maps that a user can choose for maps: the names in
# Matplotlib and the titles. They come from Matplotlib, from Crameri's
# Scientific colour maps (cmc) and from cmocean (cmo). All are
# perceptually uniform. Their lightness rises steadily, so they also
# read well with colour blindness and in grey.
MAPS = {
    'grey': 'Grey', 'viridis': 'Viridis', 'cividis': 'Cividis',
    'inferno': 'Inferno', 'magma': 'Magma', 'cmo.amp': 'Amp',
    'cmo.turbid': 'Turbid', 'cmc.bilbao': 'Bilbao', 'cmc.acton': 'Acton',
    'cmo.ice': 'Ice',
    'cmc.oslo': 'Oslo',
}

# The diverging colour map of each scheme. Both are blue below the
# middle and red above it, as light is blueshifted when a source
# approaches and redshifted when it recedes. The middle of berlin is
# dark, and the middle of vik is light.
DIVERGING = dict(dark='cmc.berlin', light='cmc.vik')

# The choices of each theme. The first theme is the default.
#
# - tint: the hue and the chroma of the greys, for each scheme. The
#   light scheme needs less, because a tint shows more on light greys.
# - lift: how much lighter the dark surfaces are than in the other
#   themes.
# - accent: the hue and the chroma of the accent. Its lightness is
#   computed, unless `lightness` gives it. With fill='bright' the fills
#   of the light scheme are bright and have dark text, e.g. for amber.
#   Otherwise they are deep and have white text.
# - ok, warn, err: the hue and the chroma of a state, if not from
#   STATES.
# - targets: the targets that differ from TARGETS, e.g. to keep the
#   accent apart from the states.
# - map: the colour map of the theme (see MAPS), or one for each scheme.
#   It goes from dark to light by night, and from light to dark by day,
#   so that low values fade into the page.
# - hue: the hue of the first of the colours that tell things apart.
# - line: the hue of the role of lines, if not LINE_HUE, e.g. to keep it
#   apart from a blue accent.
#
# An accent with a hue opposite to the tint of the greys stands out,
# e.g. amber on blue greys. An accent with a hue near the tint is
# calmer, e.g. cyan on sea greys.
CHOICES: list[dict[str, Any]] = [
    # Plain greys. The accent is white by night and black by day, so
    # only states and data have a colour.
    dict(
        id='graphite', label='Graphite',
        tint=dict(dark=(260, 0.004), light=(260, 0.002)),
        accent=dict(hue=(262, 0.006), lightness=dict(dark=0.93, light=0.22)),
        targets={'warn': dict(dark=8), 'ok': dict(light=5)},
        map=dict(dark='inferno', light='cmo.amp'), hue=250),
    # Blue greys with amber. The fills are the same amber by day and by
    # night, with dark text. By day the marks are a deeper amber and the
    # text is ochre. The warning is a yellow, to be apart from the
    # amber.
    dict(
        id='amber', label='Amber',
        tint=dict(dark=(255, 0.022), light=(255, 0.009)),
        accent=dict(hue=(79, 0.135), fill='bright'),
        warn=(105, 0.15), err=(18, 0.19),
        targets={
            'accent-text': dict(light=8.5), 'err': dict(dark=4.6),
            'warn-fill': dict(light=6.5)},
        map=dict(dark='inferno', light='cmo.amp'), hue=80),
    # Warm greys with terracotta: charcoal by night, ivory by day. The
    # warning is gold and the error crimson, to be apart from the
    # terracotta. The dark surfaces are lighter than in the other
    # themes, so the dark fills have higher targets.
    dict(
        id='clay', label='Clay',
        tint=dict(dark=(95, 0.006), light=(95, 0.012)), lift=0.07,
        accent=dict(hue=(40, 0.135), fill='bright'),
        warn=(90, 0.15), err=(14, 0.19),
        targets={
            'accent': dict(dark=5), 'accent-text': dict(light=9.5),
            'warn': dict(dark=8), 'err': dict(dark=4.6, light=5.5),
            'ok-fill': dict(dark=5.5, light=6),
            'warn-fill': dict(dark=5.5, light=5.5),
            'err-fill': dict(dark=5.5, light=5.5),
            'sel': dict(dark=8.5), 'sel-hover': dict(dark=11.5)},
        map=dict(dark='cmo.turbid', light='cmc.bilbao'), hue=40),
    # Violet greys with lavender
    dict(
        id='nebula', label='Nebula',
        tint=dict(dark=(290, 0.03), light=(290, 0.012)),
        accent=dict(hue=(288, 0.16)),
        map=dict(dark='magma', light='cmc.acton'), hue=290, line=225),
    # Sea greys with cyan
    dict(
        id='glacier', label='Glacier',
        tint=dict(dark=(225, 0.026), light=(225, 0.0105)),
        accent=dict(hue=(220, 0.12)),
        map='cmo.ice', hue=215, line=315),
]

# The lightness of the surfaces, the same in every theme except for the
# lift of the dark ones. The window (bg), behind the pictures, is white
# by day and nearly black by night, because the maps fade into it. The
# bars and the panels have the same lightness, one step from the window,
# so that they look like one frame. The fields and raised controls
# differ from the panels. A hovered row (panel2) is further from the
# window than a panel.
SURFACES = dict(
    dark=dict(
        bg=0.17, field=0.24, panel=0.21, panel2=0.267, raise_=0.24,
        line=0.295, line2=0.435),
    light=dict(
        bg=1.0, field=1.0, panel=0.976, panel2=0.944, raise_=1.0,
        line=0.91, line2=0.82))

# The targets for the lightness of the colours. The surfaces are the
# window, the fields, the panels, raised controls and a selection. A
# target that concerns the surfaces is met on all of them.
#
# - fg, fg2: the difference in lightness from the surfaces (OKLab).
# - muted, accent-text, ok, warn, err: the contrast with the surfaces
#   (WCAG). The minimum of WCAG for text is 4.5.
# - accent: the contrast of the accent, as a mark and as a fill. By
#   night it is the contrast with the surfaces. By day it is the
#   contrast of white text on the accent. The contrast with the surfaces
#   is then more than 3, the minimum of WCAG for marks.
# - accent-fill, accent-mark: used by day in place of accent if the
#   fills are bright. The first is the contrast of dark text on the
#   fill, the second the contrast of a mark with the surfaces.
# - ok-fill, warn-fill, err-fill: the contrast of the text on the fill,
#   which is dark by night and white by day.
# - sel, sel-hover: the difference of a selection from the panel, at
#   rest and hovered.
#
# The states have different targets, so that they also differ in
# lightness and stay apart with colour blindness. As text, the warning
# is the lightest in both schemes, and the error is the darkest by
# night.
TARGETS: dict[str, Any] = {
    'fg': 0.62, 'fg2': 0.52, 'muted': 4.6,
    'accent': dict(dark=6, light=4.6),
    'accent-fill': dict(light=7),
    'accent-mark': dict(light=3.6),
    'accent-text': dict(dark=6, light=5.6),
    'ok': dict(dark=7.2, light=6.2),
    'warn': dict(dark=9.5, light=4.6),
    'err': dict(dark=4.8, light=6.5),
    'ok-fill': dict(dark=4.8, light=4.6),
    'warn-fill': dict(dark=4.8, light=4.6),
    'err-fill': dict(dark=4.8, light=4.6),
    'sel': dict(dark=9.5, light=8), 'sel-hover': dict(dark=12.5, light=11),
}

# The hue and the chroma of the states: red for an error, yellow for a
# warning, green for success. The green tends to teal, which is easier
# to tell from red and yellow with colour blindness. A theme with an
# accent near one of these hues chooses its own (see CHOICES).
STATES = dict(ok=(160, 0.14), warn=(80, 0.15), err=(22, 0.18))

# The colours of the roles of the components, for their tags. Lines have
# a hue, because a line has one colour. A continuum has light of all
# colours, and gets the grey of the second text (fg2). Dust dims the
# light, and gets a warm grey.
LINE_HUE = 240
LINE_CHROMA = 0.13
DUST = (60, 0.02)

# The least difference between the low end of the map of a theme and the
# window, so that the edge of the map can be seen
MAP_FROM_WINDOW = 4.0

# The luminance of a fill above which its text is dark. White and dark
# text have about the same contrast on a fill of this luminance.
DARK_ON = 0.21

Meets = Callable[[str, str], bool]


def _text_on(fill: str, dark: str) -> str:
    return dark if luminance(fill) > DARK_ON else '#ffffff'


def _hovered(fill: str) -> str:
    # The colour of a hovered fill: lighter under dark text and darker
    # under white text, so that the contrast of the text rises
    light, chroma, hue = lch(fill)
    step = 0.05 if luminance(fill) > DARK_ON else -0.05
    return oklch(min(0.985, max(0.05, light + step)), chroma, hue)


def _fit(kind: str, hue: tuple[float, float], surfaces: list[str],
         meets: Meets) -> str:
    # The colour of a hue (hue, chroma) that meets a condition on every
    # surface: the darkest one by night, the lightest one by day
    h, c = hue
    test = lambda light: all(meets(oklch(light, c, h), s) for s in surfaces)  # noqa: E731
    light = solve(0.35, 0.99, test) if kind == 'dark' else solve(0.75, 0.08, test)
    return oklch(light, c, h)


def _by_wcag(target: float) -> Meets:
    return lambda colour, surface: contrast(colour, surface) >= target


def _by_lightness(target: float) -> Meets:
    return lambda colour, surface: \
        abs(lightness(colour) - lightness(surface)) >= target


def _sampled(
        name: str, rising: bool | None = None, start: float = 0.0
) -> list[str]:
    # The colours of a colour map at equal steps, from the fraction
    # `start` to the end. `rising` puts a sequential map in order: True
    # from dark to light, False from light to dark. The Studio has its
    # own grey, from black to white.
    def colour(fraction: float) -> str:
        if name == 'grey':
            return mix('#000000', '#ffffff', fraction)
        rgb = matplotlib.colormaps[name](fraction)[:3]
        return Color('srgb', [float(v) for v in rgb]).to_string(hex=True)

    at = np.linspace(start, 1.0, STEPS)
    rises = lightness(colour(1.0)) > lightness(colour(0.0))
    if rising is not None and rises != rising:
        at = 1.0 - at
    return [colour(float(fraction)) for fraction in at]


def maps() -> dict[str, dict[str, Any]]:
    """
    Return the colour maps that a user can choose for maps, by name.
    Each has a title and its colours, from dark to light.
    """
    return {name.split('.')[-1]: dict(title=title, colours=_sampled(name, True))
            for name, title in MAPS.items()}


def _surfaces(choices: dict[str, Any], kind: str) -> dict[str, str]:
    # The colours of the surfaces of a scheme
    hue, chroma = choices['tint'][kind]
    lift = _lift(choices, kind)
    return {name.rstrip('_'): oklch(light + lift, chroma, hue)
            for name, light in SURFACES[kind].items()}


def _lift(choices: dict[str, Any], kind: str) -> float:
    return choices.get('lift', 0) if kind == 'dark' else 0


def _categories(
        choices: dict[str, Any], kind: str, order: Sequence[int]
) -> list[str]:
    # The six colours that tell things apart. Their hues are 60 degrees
    # apart, starting from the hue of the theme. Two lightnesses
    # alternate, both in the range where a mark reads well on the panel.
    lift = min(_lift(choices, kind), 0.1)
    high, low, chroma = (0.655, 0.535 + lift, 0.16) if kind == 'dark' \
        else (0.62, 0.49, 0.16)
    return [oklch(low if i % 2 else high, chroma, choices['hue'] + 60 * k)
            for i, k in enumerate(order)]


def _category_order(choices: dict[str, Any]) -> tuple[int, ...]:
    # The order of the six hues in which neighbours differ most. Both
    # schemes use the same order, so that a thing keeps its hue by day
    # and by night. The hue of the theme comes first. The score of an
    # order is its worst value in both schemes, of the chroma, the
    # contrast with the panel, and the differences between neighbours.
    # Each is divided by the value it should reach.
    panels = {kind: _surfaces(choices, kind)['panel']
              for kind in ('dark', 'light')}

    def score(order):
        return min(
            min(lch(c)[1] / 0.1, contrast(c, panel) / 3,
                difference(c, cats[(i + 1) % 6]) / 15,
                blind_difference(c, cats[(i + 1) % 6]) / 8)
            for kind, panel in panels.items()
            for cats in [_categories(choices, kind, order)]
            for i, c in enumerate(cats))

    return max(((0, *rest) for rest in itertools.permutations(range(1, 6))),
               key=score)


def _scheme(
        choices: dict[str, Any], kind: str, order: Sequence[int]
) -> dict[str, str]:
    hue, chroma = choices['tint'][kind]
    surface = _surfaces(choices, kind)
    bg, field, panel, panel2, raise_ = (
        surface[name]
        for name in ('bg', 'field', 'panel', 'panel2', 'raise'))

    def target(name):
        return choices.get('targets', {}).get(name, {}).get(
            kind, TARGETS[name][kind])

    # The accent as a mark and as a fill. A selection is the fill with
    # the opacity that gives the target difference from the panel.
    accent_hue = choices['accent']['hue']
    given = choices['accent'].get('lightness')
    dark_text = oklch(0.2, 0.03, accent_hue[0])
    plain = [bg, field, panel, panel2, raise_]
    if given:
        accent = accent_fill = oklch(given[kind], accent_hue[1], accent_hue[0])
    elif kind == 'dark':
        accent = accent_fill = _fit(
            kind, accent_hue, plain, _by_wcag(target('accent')))
    elif choices['accent'].get('fill') == 'bright':
        accent = _fit(kind, accent_hue, plain, _by_wcag(target('accent-mark')))
        accent_fill = _fit(
            'dark', accent_hue, [dark_text], _by_wcag(target('accent-fill')))
    else:
        accent = accent_fill = _fit(
            kind, accent_hue, ['#ffffff'], _by_wcag(target('accent')))

    def opacity(name):
        return solve(0.02, 0.6, lambda a: difference(
            over(panel, accent_fill, a), panel) >= target(name))

    sel, sel_hover = opacity('sel'), opacity('sel-hover')
    surfaces = [*plain, over(panel, accent_fill, sel)]

    # The text has a weaker tint than the surfaces. The accent as text
    # is the accent itself if it is legible enough.
    def text(meets):
        return _fit(kind, (hue, chroma * 0.6), surfaces, meets)

    as_text = _by_wcag(target('accent-text'))
    accent_text = accent if given or all(as_text(accent, s) for s in surfaces) \
        else _fit(kind, accent_hue, surfaces, as_text)

    def state(name):
        return _fit(kind, choices.get(name, STATES[name]), surfaces,
                    _by_wcag(target(name)))

    def fill(name):
        return _fit(kind, choices.get(name, STATES[name]),
                    [dark_text if kind == 'dark' else '#ffffff'],
                    _by_wcag(target(f'{name}-fill')))

    ok_fill, warn_fill, err_fill = fill('ok'), fill('warn'), fill('err')

    # The sequential ramp is the colour map of the theme. It starts at
    # the first colour that differs enough from the window.
    chosen = choices['map']
    name = chosen if isinstance(chosen, str) else chosen[kind]
    ramps = (_sampled(name, kind == 'dark', start)
             for start in np.arange(0.0, 0.5, 0.01))
    seq = next(ramp for ramp in ramps
               if difference(ramp[0], bg) >= MAP_FROM_WINDOW)
    div = _sampled(DIVERGING[kind])
    cats = _categories(choices, kind, order)
    dark_bg = oklch(SURFACES['dark']['bg'], choices['tint']['dark'][1],
                    choices['tint']['dark'][0])
    fg2 = text(_by_lightness(TARGETS['fg2']))
    as_tag = _by_wcag(4.5)
    return {
        **surface,
        'fg': text(_by_lightness(TARGETS['fg'])),
        'fg2': fg2,
        'muted': text(_by_wcag(TARGETS['muted'])),
        'accent': accent,
        'accent-fill': accent_fill,
        'accent-text': accent_text,
        'on-accent': _text_on(accent_fill, dark_text),
        'ok': state('ok'),
        'warn': state('warn'),
        'err': state('err'),
        'ok-fill': ok_fill,
        'warn-fill': warn_fill,
        'on-warn': _text_on(warn_fill, dark_text),
        'err-fill': err_fill,
        'on-err': _text_on(err_fill, dark_text),
        'accent-hover': _hovered(accent_fill),
        'err-hover': _hovered(err_fill),
        'sel': see_through(accent_fill, round(sel, 3)),
        'sel-hover': see_through(accent_fill, round(sel_hover, 3)),
        'shadow': 'rgba(0, 0, 0, .5)' if kind == 'dark'
        else see_through(oklch(0.25, chroma, hue), 0.2),
        # These lie on top of maps, so they are dark in both schemes
        'dim': see_through(dark_bg, 0.55),
        'hint-bg': see_through(dark_bg, 0.72),
        'hint-fg': '#ffffff',
        'role-line': _fit(
            kind, (choices.get('line', LINE_HUE), LINE_CHROMA), surfaces,
            as_tag),
        'role-continuum': fg2,
        'role-dust': _fit(kind, DUST, surfaces, as_tag),
        **{f'cat{i + 1}': colour for i, colour in enumerate(cats)},
        **{f'seq{i}': colour for i, colour in enumerate(seq)},
        **{f'div{i}': colour for i, colour in enumerate(div)},
    }


def _shades(dark: str, light: str) -> list[str]:
    # The ten shades of a colour for Mantine, from light to dark. The
    # fifth is the colour of the dark scheme, the eighth the colour of
    # the light scheme (see primaryShade in theme.ts).
    return [
        mix('#ffffff', dark, 0.1), mix('#ffffff', dark, 0.22),
        mix('#ffffff', dark, 0.45), mix('#ffffff', dark, 0.72), dark,
        mix(dark, light, 0.33), mix(dark, light, 0.67), light,
        mix(light, '#000000', 0.2), mix(light, '#000000', 0.38)]


def build(choices: dict[str, Any]) -> dict[str, Any]:
    """
    Return a theme made from its choices. For Mantine it also has ten
    greys, made from the light scheme, and ten shades of the accent and
    of the error (see theme.ts in web/shared/design).
    """
    order = _category_order(choices)
    dark, light = (
        _scheme(choices, kind, order) for kind in ('dark', 'light'))
    hue, chroma = choices['tint']['light']
    steps = SURFACES['light']
    greys = [oklch(value, chroma, hue) for value in (
        steps['panel2'], steps['bg'], 0.905, steps['line'], steps['line2'],
        0.7, 0.58)]
    return dict(
        id=choices['id'],
        label=choices['label'],
        dark=dark,
        light=light,
        greys=[*greys, light['muted'], light['fg2'], light['fg']],
        shades=dict(
            accent=_shades(dark['accent-fill'], light['accent-fill']),
            err=_shades(dark['err-fill'], light['err-fill'])))
