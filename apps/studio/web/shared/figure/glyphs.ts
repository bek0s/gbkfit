// The text of a figure as the outlines of its glyphs, so that the figure is
// the same wherever it is opened.
import type { Font, Path } from 'opentype.js';
import { standIn, type PageFonts } from './fonts';
import { shape } from './shape';

// The baseline of a line of text in its box (its glyphs in the middle of
// the box, as CSS lays them out)
export function baseline(box: DOMRect, style: CSSStyleDeclaration, fonts: PageFonts): number {
  const font = fonts.fontFor(style, 'x');
  const size = parseFloat(style.fontSize);
  if (!font) return box.top + box.height / 2 + size * 0.35;
  const { ascender, descender, unitsPerEm } = font;
  return box.top + box.height / 2 + ((ascender + descender) / 2 / unitsPerEm) * size;
}

// The width of a text in a style (px), as its glyphs advance
export function advance(text: string, style: CSSStyleDeclaration, fonts: PageFonts): number {
  const size = parseFloat(style.fontSize);
  const spacing = parseFloat(style.letterSpacing) || 0;
  let width = 0;
  for (const character of text) {
    const font = fonts.fontFor(style, character);
    width += (font ? font.getAdvanceWidth(character, size) : size / 2) + spacing;
  }
  return width;
}

// A text as the outlines of its glyphs, from a point of its baseline, in
// its style (its font, size, weight, colour, letter spacing, case; its size
// and colour, if given, of another kind: e.g. of the text of an SVG, in its
// units and of its fill)
export function glyphs(
  text: string,
  x: number,
  y: number,
  style: CSSStyleDeclaration,
  fonts: PageFonts,
  { size = parseFloat(style.fontSize), fill = style.color }: { size?: number; fill?: string } = {},
): SVGElement {
  const shown = style.textTransform === 'uppercase' ? text.toUpperCase() : text;
  const spacing = parseFloat(style.letterSpacing) || 0;
  const paths: string[] = [];
  let at = x;
  // (runs of characters of one font, set as the font sets them, or one
  // character at a time where the letters are spaced)
  const characters = [...shown];
  const has = (font: Font | null, character: string) =>
    font !== null && font.charToGlyphIndex(character) > 0;
  let start = 0;
  while (start < characters.length) {
    const font = fonts.fontFor(style, characters[start]);
    if (!has(font, characters[start])) {
      // (a glyph none has: a stand-in, if any, else a gap)
      const other = standIn(characters[start]);
      const otherFont = other && fonts.fontFor(style, other.text);
      if (other && otherFont && has(otherFont, other.text)) {
        paths.push(
          pathData(otherFont.getPath(other.text, at, y + other.shift * size, size * other.scale)),
        );
        at += otherFont.getAdvanceWidth(other.text, size * other.scale) + spacing;
      } else at += size / 2 + spacing;
      start += 1;
      continue;
    }
    let end = start + 1;
    if (!spacing)
      while (
        end < characters.length &&
        fonts.fontFor(style, characters[end]) === font &&
        has(font, characters[end])
      )
        end++;
    const run = characters.slice(start, end).join('');
    paths.push(pathData(font!.getPath(run, at, y, size)));
    at += font!.getAdvanceWidth(run, size) + spacing * (end - start);
    start = end;
  }
  return shape('path', { d: paths.join(' '), fill });
}

// The halo of a text (its outlines), which goes under it: of a colour, and
// of a width (px) about its glyphs
export function haloOf(outline: SVGElement, colour: string, width: number): SVGElement {
  const halo = outline.cloneNode() as SVGElement;
  halo.setAttribute('stroke', colour);
  halo.setAttribute('stroke-width', String(width));
  halo.setAttribute('stroke-linejoin', 'round');
  return halo;
}

// The data of an SVG path of the outlines of glyphs (to a hundredth of a
// pixel; not of Path.toPathData, whose rounding of 2.0 writes NaN for a
// coordinate a hair above a whole number)
function pathData(path: Path): string {
  return path.commands
    .map((command) => {
      if (command.type === 'Z') return 'Z';
      const values =
        command.type === 'C'
          ? [command.x1, command.y1, command.x2, command.y2, command.x, command.y]
          : command.type === 'Q'
            ? [command.x1, command.y1, command.x, command.y]
            : [command.x, command.y];
      return command.type + values.map((value) => value.toFixed(2)).join(' ');
    })
    .join('');
}
