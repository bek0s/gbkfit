// The export of a view of a board (see Board): the view as a figure, what
// it shows as laid out on the page (its maps and their names, its colour
// bars, its plots), as an SVG in the pixels of the page, its text as the
// outlines of its glyphs (of the fonts of the page, so that the figure is
// the same wherever it is opened); a PNG of it (twice as fine as the page),
// and a PDF (vector: its lines and text stay sharp at any size, its maps
// are pictures); and a file the browser saves. A figure is for paper: on white, in the colours
// of the light scheme, whatever the page is in. What a view does not show
// of itself (the cursor, the ends of cuts to drag, its controls) is left
// out, and so is whatever is marked data-export="skip"; its caption is of
// the figure alone (see BoardBody).
import { jsPDF } from 'jspdf';
import { parse, type Font, type Path } from 'opentype.js';
import { flushSync } from 'react-dom';
import { svg2pdf } from 'svg2pdf.js';
import { save } from '../../components/save';

const SVG = 'http://www.w3.org/2000/svg';

// The margin of a figure (px), and how much finer than the page a PNG is
const MARGIN = 12;
const PNG_SCALE = 2;

// The most pixels across a map of a figure (each pixel of a map is drawn
// as a block of pixels, so that a PDF viewer does not blur it)
const MOST_PIXELS = 2048;

// What a figure leaves out
const LEFT_OUT = '[data-export="skip"], .board-cross, .board-end, .spectrum-grip, .ui-menu-caret';

// What marks the page with its scheme (see useScheme)
const SCHEME = 'data-mantine-color-scheme';

// The presentation of the lines and shapes of the SVG of a view, as its
// styles give them, that a figure keeps on each (it has no style sheet)
const PRESENTATION = [
  'fill',
  'fill-opacity',
  'stroke',
  'stroke-width',
  'stroke-opacity',
  'stroke-dasharray',
  'stroke-linecap',
  'stroke-linejoin',
  'opacity',
];

interface Figure {
  svg: SVGSVGElement;
  width: number;
  height: number;
}

// Save a view as a PNG
export async function savePng(view: HTMLElement, name: string): Promise<void> {
  const { svg, width, height } = await figureOf(view);
  const image = new Image();
  const url = URL.createObjectURL(
    new Blob([new XMLSerializer().serializeToString(svg)], { type: 'image/svg+xml' }),
  );
  try {
    image.src = url;
    await image.decode();
  } finally {
    URL.revokeObjectURL(url);
  }
  const canvas = document.createElement('canvas');
  canvas.width = Math.round(width * PNG_SCALE);
  canvas.height = Math.round(height * PNG_SCALE);
  canvas.getContext('2d')!.drawImage(image, 0, 0, canvas.width, canvas.height);
  const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, 'image/png'));
  if (blob) save(blob, `${name}.png`);
}

// Save a view as a PDF, of the size of the view on the page (a pixel
// three quarters of a point, as CSS has it: 96 to the inch)
export async function savePdf(view: HTMLElement, name: string): Promise<void> {
  const { svg, width, height } = await figureOf(view);
  const [w, h] = [width * 0.75, height * 0.75];
  const pdf = new jsPDF({
    unit: 'pt',
    format: [w, h],
    orientation: w > h ? 'landscape' : 'portrait',
    compress: true,
  });
  // (in the page while it is read, as svg2pdf reads it, out of sight)
  const holder = document.createElement('div');
  holder.style.cssText = 'position: fixed; left: -100000px; top: 0;';
  holder.appendChild(svg);
  document.body.appendChild(holder);
  try {
    await svg2pdf(svg, pdf, { x: 0, y: 0, width: w, height: h });
  } finally {
    holder.remove();
  }
  save(pdf.output('blob'), `${name}.pdf`);
}

// The figure of a view (its fonts read first)
async function figureOf(view: HTMLElement): Promise<Figure> {
  const fonts = await pageFonts(view);
  return onPaper(view, () => drawn(view, fonts));
}

// What is made of a view while the page is in its light scheme, the ground
// of the view white. The page is as it was again before the next frame, so
// that none of it is seen: nothing here waits for more than the end of what
// runs (a mutation is told then, first to what follows the scheme, whose
// changes are drawn at once)
async function onPaper<T>(view: HTMLElement, make: () => T): Promise<T> {
  const root = document.documentElement;
  const scheme = root.getAttribute(SCHEME) ?? 'dark';
  const paper = document.createElement('style');
  paper.textContent =
    '* { transition: none !important; } .board-caption { display: block !important; }';
  document.head.append(paper);
  view.style.setProperty('--bg', '#fff');
  try {
    await new Promise<void>((resolve) => {
      const observer = new MutationObserver(() => {
        observer.disconnect();
        flushSync(() => {});
        resolve();
      });
      observer.observe(root, { attributes: true, attributeFilter: [SCHEME] });
      root.setAttribute(SCHEME, 'light');
    });
    return make();
  } finally {
    root.setAttribute(SCHEME, scheme);
    view.style.removeProperty('--bg');
    paper.remove();
  }
}

// The figure of a view as it is on the page: each of its parts where it is
// (from the top left of the view), in a box that holds them all with a
// margin, on white
function drawn(view: HTMLElement, fonts: PageFonts): Figure {
  const origin = view.getBoundingClientRect();
  const parts: SVGElement[] = [];
  const bounds = { left: Infinity, top: Infinity, right: -Infinity, bottom: -Infinity };
  const place = (box: DOMRect) => {
    bounds.left = Math.min(bounds.left, box.left - origin.left);
    bounds.top = Math.min(bounds.top, box.top - origin.top);
    bounds.right = Math.max(bounds.right, box.right - origin.left);
    bounds.bottom = Math.max(bounds.bottom, box.bottom - origin.top);
  };
  const at = (box: DOMRect) => ({
    x: box.left - origin.left,
    y: box.top - origin.top,
    width: box.width,
    height: box.height,
  });
  const walk = (element: Element) => {
    if (element.matches(LEFT_OUT)) return;
    const style = getComputedStyle(element);
    if (style.display === 'none' || style.visibility === 'hidden' || Number(style.opacity) === 0)
      return;
    const box = element.getBoundingClientRect();
    if (box.width > 0 && box.height > 0) {
      const background = boxOf(element, style, at(box));
      if (background.length) {
        parts.push(...background);
        place(box);
      }
    }
    if (element instanceof HTMLCanvasElement) {
      parts.push(pictureOf(element, style, at(box)));
      place(box);
      return;
    }
    if (element instanceof SVGSVGElement) {
      const isClipped = style.overflow !== 'visible';
      parts.push(drawingOf(element, at(box), fonts, isClipped));
      place(box);
      // (the numbers that hang out of a plot)
      if (!isClipped)
        for (const text of element.querySelectorAll('text')) place(text.getBoundingClientRect());
      return;
    }
    for (const node of element.childNodes) {
      if (node.nodeType === Node.TEXT_NODE && node.textContent?.trim()) {
        // (its shadow, if it has one, as a halo)
        const shadow = style.textShadow.match(/rgba?\([^)]*\)/)?.[0];
        for (const line of textLines(node as Text)) {
          const outline = glyphs(
            line.text,
            line.box.left - origin.left,
            baseline(line.box, style, fonts) - origin.top,
            style,
            fonts,
          );
          parts.push(...(shadow ? [haloOf(outline, shadow, 3)] : []), outline);
          place(line.box);
        }
      } else if (node instanceof Element) {
        walk(node);
      }
    }
  };
  walk(view);
  const width = bounds.right - bounds.left + 2 * MARGIN;
  const height = bounds.bottom - bounds.top + 2 * MARGIN;
  const svg = document.createElementNS(SVG, 'svg');
  svg.setAttribute('xmlns', SVG);
  svg.setAttribute('width', String(width));
  svg.setAttribute('height', String(height));
  svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
  svg.appendChild(shape('rect', { x: 0, y: 0, width, height, fill: '#ffffff' }));
  const content = shape('g', {
    transform: `translate(${MARGIN - bounds.left} ${MARGIN - bounds.top})`,
  });
  content.append(...parts);
  svg.appendChild(content);
  return { svg, width, height };
}

// An element of the figure, of its attributes
function shape(name: string, attributes: Record<string, string | number>): SVGElement {
  const element = document.createElementNS(SVG, name);
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, String(value));
  return element;
}

function transparent(colour: string): boolean {
  return colour === 'transparent' || /rgba\(.*,\s*0\)$/.test(colour);
}

// The box of an element: its background (a colour, or a gradient, e.g. the
// ramp of a colour bar) and its border, with its rounded corners
function boxOf(
  element: Element,
  style: CSSStyleDeclaration,
  { x, y, width, height }: { x: number; y: number; width: number; height: number },
): SVGElement[] {
  const parts: SVGElement[] = [];
  const radius = parseFloat(style.borderTopLeftRadius) || 0;
  const frame = { x, y, width, height, rx: Math.min(radius, width / 2, height / 2) };
  // (as filtered: grey, e.g. the ramp of the data under contours)
  const shown = /grayscale\((1|100%)\)/.test(style.filter) ? grey : (colour: string) => colour;
  if (!transparent(style.backgroundColor))
    parts.push(shape('rect', { ...frame, fill: shown(style.backgroundColor) }));
  const gradient = style.backgroundImage.startsWith('linear-gradient')
    ? gradientOf(style.backgroundImage)
    : null;
  if (gradient) {
    const id = `g${Math.random().toString(36).slice(2)}`;
    const definition = shape('linearGradient', { id, ...gradient.direction });
    for (const [colour, offset] of gradient.stops)
      definition.appendChild(shape('stop', { offset, 'stop-color': shown(colour) }));
    const defs = shape('defs', {});
    defs.appendChild(definition);
    parts.push(defs, shape('rect', { ...frame, fill: `url(#${id})` }));
  }
  const border = parseFloat(style.borderTopWidth) || 0;
  if (
    border > 0 &&
    style.borderTopStyle !== 'none' &&
    !transparent(style.borderTopColor) &&
    !(element instanceof HTMLCanvasElement)
  ) {
    parts.push(
      shape('rect', {
        ...frame,
        x: x + border / 2,
        y: y + border / 2,
        width: width - border,
        height: height - border,
        fill: 'none',
        stroke: style.borderTopColor,
        'stroke-width': border,
      }),
    );
  }
  // (a line under it alone, e.g. a scale)
  const under = parseFloat(style.borderBottomWidth) || 0;
  if (under > 0 && border === 0 && style.borderBottomStyle !== 'none')
    parts.push(
      shape('rect', {
        x,
        y: y + height - under,
        width,
        height: under,
        fill: style.borderBottomColor,
      }),
    );
  return parts;
}

// A colour of CSS (rgb or rgba) in grey, as the filter grayscale(1) makes
// it (of its luminance, in the weights of that filter)
function grey(colour: string): string {
  const [r, g, b] = (colour.match(/[\d.]+/g) ?? ['0', '0', '0']).map(Number);
  const level = Math.round(0.2126 * r + 0.7152 * g + 0.0722 * b);
  return `rgb(${level}, ${level}, ${level})`;
}

// The direction and the stops (colour, offset) of a linear gradient of CSS,
// as computed (e.g. 'linear-gradient(to right, rgb(0, 0, 4), rgb(...) 50%)')
function gradientOf(
  css: string,
): { direction: Record<string, string>; stops: [string, string][] } | null {
  const directions: Record<string, Record<string, string>> = {
    'to right': { x1: '0', y1: '0', x2: '1', y2: '0' },
    'to left': { x1: '1', y1: '0', x2: '0', y2: '0' },
    'to top': { x1: '0', y1: '1', x2: '0', y2: '0' },
    'to bottom': { x1: '0', y1: '0', x2: '0', y2: '1' },
  };
  const direction =
    Object.keys(directions).find((name) => css.includes(`(${name},`)) ?? 'to bottom';
  const colours = [...css.matchAll(/(rgba?\([^)]*\))(?:\s+([\d.]+%))?/g)];
  if (colours.length < 2) return null;
  return {
    direction: directions[direction],
    stops: colours.map((match, i) => [
      match[1],
      match[2] ?? `${(i / (colours.length - 1)) * 100}%`,
    ]),
  };
}

// A map of a canvas, as drawn (and as filtered: grey under contours), each
// of its pixels a block, so that it stays sharp
function pictureOf(
  canvas: HTMLCanvasElement,
  style: CSSStyleDeclaration,
  box: { x: number; y: number; width: number; height: number },
): SVGElement {
  const block = Math.max(
    1,
    Math.min(
      Math.ceil((box.width * PNG_SCALE) / canvas.width),
      Math.floor(MOST_PIXELS / Math.max(canvas.width, canvas.height)),
    ),
  );
  const copy = document.createElement('canvas');
  copy.width = canvas.width * block;
  copy.height = canvas.height * block;
  const context = copy.getContext('2d')!;
  context.imageSmoothingEnabled = false;
  if (style.filter && style.filter !== 'none') context.filter = style.filter;
  context.drawImage(canvas, 0, 0, copy.width, copy.height);
  return shape('image', { ...box, href: copy.toDataURL('image/png'), preserveAspectRatio: 'none' });
}

// A drawing of the page (an SVG: lines over a map, or a plot) in its box:
// its parts, with the presentation its styles give them, in its own units
// (its viewBox) stretched to its box as on the page; lines that keep their
// width on the page keep it; its text as outlines; within its box, if the
// page clips it to that
function drawingOf(
  svg: SVGSVGElement,
  box: { x: number; y: number; width: number; height: number },
  fonts: PageFonts,
  isClipped: boolean,
): SVGElement {
  const view = svg.viewBox.baseVal;
  const [vx, vy, vw, vh] =
    view && view.width > 0
      ? [view.x, view.y, view.width, view.height]
      : [0, 0, box.width, box.height];
  const [sx, sy] = [box.width / vw, box.height / vh];
  const group = shape('g', {
    transform: `translate(${box.x} ${box.y}) scale(${sx} ${sy}) translate(${-vx} ${-vy})`,
  });
  const copy = (from: Element, into: SVGElement) => {
    for (const child of from.children) {
      if (child.matches(LEFT_OUT)) continue;
      const style = getComputedStyle(child);
      if (style.display === 'none' || style.visibility === 'hidden') continue;
      if (child.tagName === 'text') {
        const text = child as SVGTextElement;
        const size = parseFloat(style.fontSize);
        const width = advance(text.textContent ?? '', style, fonts);
        const anchor =
          style.textAnchor === 'middle' ? width / 2 : style.textAnchor === 'end' ? width : 0;
        const outline = glyphs(
          text.textContent ?? '',
          Number(text.getAttribute('x') ?? 0) - anchor,
          Number(text.getAttribute('y') ?? 0),
          style,
          fonts,
          { size, fill: style.fill },
        );
        if (text.getAttribute('transform'))
          outline.setAttribute('transform', text.getAttribute('transform')!);
        if (style.stroke !== 'none')
          into.appendChild(haloOf(outline, style.stroke, parseFloat(style.strokeWidth)));
        into.appendChild(outline);
        continue;
      }
      const clone = child.cloneNode(false) as SVGElement;
      clone.removeAttribute('class');
      clone.removeAttribute('style');
      for (const name of PRESENTATION) {
        const value = style.getPropertyValue(name);
        if (value) clone.setAttribute(name, value);
      }
      // (a line that keeps its width on the page: in the units of the
      // drawing, as wide as on the page, and so its dashes)
      if (style.getPropertyValue('vector-effect') === 'non-scaling-stroke') {
        const scale = (sx + sy) / 2;
        clone.setAttribute('stroke-width', String((parseFloat(style.strokeWidth) || 1) / scale));
        const dashes = style.strokeDasharray
          .split(/[\s,]+/)
          .map(parseFloat)
          .filter(Number.isFinite);
        if (dashes.length)
          clone.setAttribute('stroke-dasharray', dashes.map((dash) => dash / scale).join(' '));
      }
      into.appendChild(clone);
      copy(child, clone);
    }
  };
  copy(svg, group);
  if (!isClipped) return group;
  const id = `c${Math.random().toString(36).slice(2)}`;
  const clip = shape('clipPath', { id });
  clip.appendChild(shape('rect', box));
  const holder = shape('g', { 'clip-path': `url(#${id})` });
  holder.append(clip, group);
  return holder;
}

// The lines of a text of the page, as laid out: each its text and its box
function textLines(node: Text): { text: string; box: DOMRect }[] {
  const text = node.textContent ?? '';
  const range = document.createRange();
  // (its words, from the first to the last: the spaces about them are not
  // drawn, nor counted where it starts)
  const start = text.length - text.trimStart().length;
  range.setStart(node, start);
  range.setEnd(node, text.trimEnd().length);
  const boxes = range.getClientRects();
  if (boxes.length <= 1)
    return boxes.length
      ? [{ text: text.replace(/\s+/g, ' ').trim(), box: range.getBoundingClientRect() }]
      : [];
  // (wrapped: its words, by the line each is on)
  const lines: { text: string; box: DOMRect }[] = [];
  for (const match of text.matchAll(/\S+/g)) {
    range.setStart(node, match.index!);
    range.setEnd(node, match.index! + match[0].length);
    const box = range.getBoundingClientRect();
    const last = lines[lines.length - 1];
    if (last && Math.abs(last.box.top - box.top) < box.height / 2) {
      last.text += ` ${match[0]}`;
      last.box = new DOMRect(
        last.box.left,
        last.box.top,
        box.right - last.box.left,
        last.box.height,
      );
    } else lines.push({ text: match[0], box });
  }
  return lines;
}

// The baseline of a line of text in its box (its glyphs in the middle of
// the box, as CSS lays them out)
function baseline(box: DOMRect, style: CSSStyleDeclaration, fonts: PageFonts): number {
  const font = fonts.fontFor(style, 'x');
  const size = parseFloat(style.fontSize);
  if (!font) return box.top + box.height / 2 + size * 0.35;
  const { ascender, descender, unitsPerEm } = font;
  return box.top + box.height / 2 + ((ascender + descender) / 2 / unitsPerEm) * size;
}

// The fonts of the page, by family and weight, as its style sheets give
// them (its @font-face rules: a file for each range of characters), read
// as they are needed, those of the characters of a view first
interface PageFonts {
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

async function pageFonts(view: HTMLElement): Promise<PageFonts> {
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
    if (element.matches(LEFT_OUT)) return;
    const style = getComputedStyle(element);
    if (style.display === 'none') return;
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
function standIn(character: string): { text: string; scale: number; shift: number } | null {
  const text = character.normalize('NFKC');
  if (text === character || [...text].length !== 1) return null;
  const code = character.codePointAt(0)!;
  const subscript = (code >= 0x1d62 && code <= 0x1d6a) || (code >= 0x2080 && code <= 0x209c);
  return { text, scale: 0.7, shift: subscript ? 0.18 : -0.38 };
}

// The width of a text in a style (px), as its glyphs advance
function advance(text: string, style: CSSStyleDeclaration, fonts: PageFonts): number {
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
function glyphs(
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
function haloOf(outline: SVGElement, colour: string, width: number): SVGElement {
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
