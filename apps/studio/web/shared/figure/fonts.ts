// The fonts of the page as opentype.js reads them, for the outlines of the
// text of a figure (see glyphs.ts).
import { parse, type Font } from 'opentype.js';
import { isLeftOut } from './shape';

// The fonts of the page, by family and weight, as its style sheets give
// them (its @font-face rules: a file for each range of characters), read
// as they are needed, those of the characters of a view first
export interface PageFonts {
  fontFor: (style: CSSStyleDeclaration, character: string) => Font | null;
}

interface Face {
  family: string;
  weight: number;
  ranges: [number, number][];
  url: string;
}

// (the fonts read, by their files: once for every figure)
const read = new Map<string, Promise<Font | null>>();

export async function pageFonts(view: HTMLElement): Promise<PageFonts> {
  const faces = fontFaces();
  const loaded = new Map<string, Font | null>();
  // (the faces of the characters of the view, read before it is drawn)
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
    // What is of the figure alone is not on the page yet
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

// The faces of the fonts of the page: of its @font-face rules, each with
// the file of the format opentype.js reads (WOFF, not WOFF2)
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

// The ranges of characters of a unicode-range of CSS (all, without one)
function unicodeRanges(css: string): [number, number][] {
  if (!css.trim()) return [[0, 0x10ffff]];
  return css.split(',').map((part) => {
    const [low, high] = part.trim().replace(/^U\+/i, '').split('-');
    if (low.includes('?'))
      return [parseInt(low.replace(/\?/g, '0'), 16), parseInt(low.replace(/\?/g, 'F'), 16)];
    return [parseInt(low, 16), parseInt(high ?? low, 16)];
  });
}

// The face of a character in a style: of the first of its families that the
// page has, of the nearest weight, whose ranges hold the character; or else
// of the first other family of the page that holds it (as the page falls
// back to another font, e.g. for Greek)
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

// A character no font of the page has a glyph of, as another of a size
// and a shift of the baseline (in fractions of the size): a subscript or
// superscript letter (e.g. the r of χ²ᵣ) as its letter, smaller, lowered or
// raised; none for others
export function standIn(character: string): { text: string; scale: number; shift: number } | null {
  const text = character.normalize('NFKC');
  if (text === character || [...text].length !== 1) return null;
  const code = character.codePointAt(0)!;
  const subscript = (code >= 0x1d62 && code <= 0x1d6a) || (code >= 0x2080 && code <= 0x209c);
  return { text, scale: 0.7, shift: subscript ? 0.18 : -0.38 };
}
