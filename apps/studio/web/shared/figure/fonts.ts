// The fonts of the page as opentype.js reads them, for the outlines of the texts of a figure (see
// glyphs.ts).
import { parse, type Font } from 'opentype.js';
import { isLeftOut } from './shape';

// Gives the font for a character in a style. The fonts are those of the @font-face rules of the
// page, which have one file for each range of characters. Only the files that a view needs are
// read.
export interface PageFonts {
  fontFor: (style: CSSStyleDeclaration, character: string) => Font | null;
}

interface Face {
  family: string;
  weight: number;
  ranges: [number, number][];
  url: string;
}

// The fonts that have been read, by the URL of their file. They are kept for the next figure.
const read = new Map<string, Promise<Font | null>>();

export async function pageFonts(view: HTMLElement): Promise<PageFonts> {
  const faces = fontFaces();
  const loaded = new Map<string, Font | null>();
  // The faces of all characters of the view. Their files must be read before the view is drawn.
  const needed = new Set<Face>();
  const usedBy = (style: CSSStyleDeclaration, text: string) => {
    for (const character of text) {
      for (const each of [character, standIn(character)?.text]) {
        const face = each === undefined ? null : faceFor(faces, style, each);
        if (face) needed.add(face);
      }
    }
  };
  const collect = (element: Element) => {
    if (isLeftOut(element)) return;
    const style = getComputedStyle(element);
    // What only a figure shows is still hidden on the page
    if (style.display === 'none' && !element.matches('[data-export="only"]')) return;
    for (const node of element.childNodes) {
      if (node.nodeType === Node.TEXT_NODE && node.textContent?.trim())
        usedBy(style, node.textContent + 'x');
      else if (node instanceof Element) collect(node);
    }
  };
  collect(view);
  await Promise.all(
    [...needed].map(async (face) => {
      if (!read.has(face.url)) read.set(face.url, fetchFont(face.url));
      loaded.set(face.url, await read.get(face.url)!);
    }),
  );
  return {
    fontFor: (style, character) => {
      const face = faceFor(faces, style, character);
      return face ? (loaded.get(face.url) ?? null) : null;
    },
  };
}

async function fetchFont(url: string): Promise<Font | null> {
  try {
    const response = await fetch(url);
    return response.ok ? parse(await response.arrayBuffer()) : null;
  } catch {
    return null;
  }
}

// The faces of the @font-face rules of the page. For each face the WOFF file is taken, because
// opentype.js cannot read WOFF2.
function fontFaces(): Face[] {
  const faces: Face[] = [];
  for (const sheet of document.styleSheets) {
    let rules: CSSRuleList;
    try {
      rules = sheet.cssRules;
    } catch {
      continue;
    }
    for (const rule of rules) {
      if (!(rule instanceof CSSFontFaceRule)) continue;
      const style = rule.style;
      const url = [...style.getPropertyValue('src').matchAll(/url\(["']?([^"')]+)["']?\)/g)]
        .map((match) => match[1])
        .find((each) => /\.woff(\?|$)/.test(each));
      if (!url) continue;
      faces.push({
        family: style.getPropertyValue('font-family').replace(/["']/g, '').trim(),
        weight: Number(style.getPropertyValue('font-weight')) || 400,
        ranges: unicodeRanges(style.getPropertyValue('unicode-range')),
        url: new URL(url, sheet.href ?? location.href).href,
      });
    }
  }
  return faces;
}

// The ranges of a CSS unicode-range; all characters if it is empty
function unicodeRanges(css: string): [number, number][] {
  if (!css.trim()) return [[0, 0x10ffff]];
  return css.split(',').map((part) => {
    const [low, high] = part.trim().replace(/^U\+/i, '').split('-');
    if (low.includes('?'))
      return [parseInt(low.replace(/\?/g, '0'), 16), parseInt(low.replace(/\?/g, 'F'), 16)];
    return [parseInt(low, 16), parseInt(high ?? low, 16)];
  });
}

// The face for a character in a style. The families of the style are tried in their order, and then
// the other families of the page, as a browser does it, e.g. for Greek letters. Within a family the
// nearest weight is taken.
function faceFor(faces: Face[], style: CSSStyleDeclaration, character: string): Face | null {
  const code = character.codePointAt(0) ?? 0;
  const weight = Number(style.fontWeight) || 400;
  const families = style.fontFamily.split(',').map((each) => each.replace(/["']/g, '').trim());
  const others = [...new Set(faces.map((face) => face.family))].filter(
    (family) => !families.includes(family),
  );
  for (const family of [...families, ...others]) {
    const holding = faces.filter(
      (face) =>
        face.family === family && face.ranges.some(([low, high]) => code >= low && code <= high),
    );
    if (holding.length)
      return holding.reduce((best, face) =>
        Math.abs(face.weight - weight) < Math.abs(best.weight - weight) ? face : best,
      );
  }
  return null;
}

// A replacement for a character that no font of the page has; null if there is none. A subscript or
// superscript letter, e.g. the r of χ²ᵣ, is replaced by the plain letter, smaller and shifted.
// `scale` and `shift` are fractions of the size of the text.
export function standIn(character: string): { text: string; scale: number; shift: number } | null {
  const text = character.normalize('NFKC');
  if (text === character || [...text].length !== 1) return null;
  const code = character.codePointAt(0)!;
  const subscript = (code >= 0x1d62 && code <= 0x1d6a) || (code >= 0x2080 && code <= 0x209c);
  return { text, scale: 0.7, shift: subscript ? 0.18 : -0.38 };
}
