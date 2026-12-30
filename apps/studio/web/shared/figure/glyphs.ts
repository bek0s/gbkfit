// Draws the texts of a figure as outlines, so that a figure looks the same wherever it is opened.
import type { Font, Path } from 'opentype.js';
import { standIn, type PageFonts } from './fonts';
import { shape } from './shape';

// The y of the baseline of a line of text. CSS centres the glyphs in the box of the line.
export function baseline(box: DOMRect, style: CSSStyleDeclaration, fonts: PageFonts): number {
  const font = fonts.fontFor(style, 'x');
  const size = parseFloat(style.fontSize);
  if (!font) return box.top + box.height / 2 + size * 0.35;
  const { ascender, descender, unitsPerEm } = font;
  return box.top + box.height / 2 + ((ascender + descender) / 2 / unitsPerEm) * size;
}

// The width of a text (px)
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

// The outlines of a text whose baseline starts at a point. The style gives the font, the size, the
// colour and the spacing. A text of an SVG gives its own size, in the units of the SVG, and its own
// fill.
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
  // Characters of one font are drawn together, as the font sets them. With letter spacing each
  // character is drawn by itself.
  const characters = [...shown];
  const has = (font: Font | null, character: string) =>
    font !== null && font.charToGlyphIndex(character) > 0;
  let start = 0;
  while (start < characters.length) {
    const font = fonts.fontFor(style, characters[start]);
    if (!has(font, characters[start])) {
      // No font has this character. Draw its replacement, or leave a gap.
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

// The halo that goes under a text, made from the outlines of the text. `width` is in px.
export function haloOf(outline: SVGElement, colour: string, width: number): SVGElement {
  const halo = outline.cloneNode() as SVGElement;
  halo.setAttribute('stroke', colour);
  halo.setAttribute('stroke-width', String(width));
  halo.setAttribute('stroke-linejoin', 'round');
  return halo;
}

// The path of glyphs as the data of an SVG path. Path.toPathData of opentype.js cannot be used: its
// version 2.0 writes NaN for a number just above a whole one.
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
