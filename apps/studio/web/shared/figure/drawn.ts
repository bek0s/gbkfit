// Draws a view of the page as an SVG. Everything the view shows, such as maps, colour bars, plots
// and texts, stands where it is on the page, in the pixels of the page.
import type { PageFonts } from './fonts';
import { advance, baseline, glyphs, haloOf } from './glyphs';
import { isLeftOut, newSvg, shape, type Box } from './shape';

// The margin of a figure (px), and how much finer than on the page the maps are at least
const MARGIN = 12;
const FINER = 2;

// The most pixels across a map. Each pixel of a map is drawn as a block of pixels, so that a PDF
// viewer does not blur it.
const MOST_PIXELS = 2048;

// The style properties of lines and shapes that are copied to each element, as a figure has no
// style sheet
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

export interface DrawnFigure {
  svg: SVGSVGElement;
  width: number;
  height: number;
}

// The figure of a view, on white and with a margin. The figure is as large as what is drawn in it.
export function drawn(view: HTMLElement, fonts: PageFonts): DrawnFigure {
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
    if (isLeftOut(element)) return;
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
      // The numbers of a plot can lie outside the box of the plot
      if (!isClipped)
        for (const text of element.querySelectorAll('text')) place(text.getBoundingClientRect());
      return;
    }
    for (const node of element.childNodes) {
      if (node.nodeType === Node.TEXT_NODE && node.textContent?.trim()) {
        // The shadow of the text, which is drawn as a halo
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
  const svg = newSvg(width, height);
  svg.appendChild(shape('rect', { x: 0, y: 0, width, height, fill: '#ffffff' }));
  const content = shape('g', {
    transform: `translate(${MARGIN - bounds.left} ${MARGIN - bounds.top})`,
  });
  content.append(...parts);
  svg.appendChild(content);
  return { svg, width, height };
}

function transparent(colour: string): boolean {
  return colour === 'transparent' || /rgba\(.*,\s*0\)$/.test(colour);
}

// The background and the border of an element. The background can be a colour or a gradient, e.g.
// in a colour bar.
function boxOf(
  element: Element,
  style: CSSStyleDeclaration,
  { x, y, width, height }: Box,
): SVGElement[] {
  const parts: SVGElement[] = [];
  const radius = parseFloat(style.borderTopLeftRadius) || 0;
  const frame = { x, y, width, height, rx: Math.min(radius, width / 2, height / 2) };
  // A shadow on all sides, e.g. of a scale bar, is drawn as a halo, because a figure cannot blur
  const glow = style.boxShadow.match(/^(rgba?\([^)]*\)) 0px 0px ([\d.]+)px 0px$/);
  if (glow) {
    const out = Number(glow[2]) / 2;
    const about = { x: x - out, y: y - out, width: width + 2 * out, height: height + 2 * out };
    parts.push(shape('rect', { ...about, fill: glow[1] }));
  }
  // The filter of the element can turn its colours grey, e.g. of the data under contours
  const shown = /grayscale\((1|100%)\)/.test(style.filter) ? grey : (colour: string) => colour;
  if (!transparent(style.backgroundColor))
    parts.push(shape('rect', { ...frame, fill: shown(style.backgroundColor) }));
  const gradient = style.backgroundImage.startsWith('linear-gradient')
    ? stopsOf(style.backgroundImage)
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
  // A border at the bottom only, e.g. of a scale bar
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

// The grey of a CSS colour (rgb or rgba), with the weights of the CSS filter grayscale(1)
function grey(colour: string): string {
  const [r, g, b] = (colour.match(/[\d.]+/g) ?? ['0', '0', '0']).map(Number);
  const level = Math.round(0.2126 * r + 0.7152 * g + 0.0722 * b);
  return `rgb(${level}, ${level}, ${level})`;
}

// The direction of a CSS gradient and its stops (colour and offset), read from the computed style,
// e.g. 'linear-gradient(to right, rgb(0, 0, 4), rgb(...) 50%)'
function stopsOf(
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

// The picture of a map on a canvas, with its filter. Each pixel becomes a block of pixels, so that
// it stays sharp.
function pictureOf(canvas: HTMLCanvasElement, style: CSSStyleDeclaration, box: Box): SVGElement {
  const block = Math.max(
    1,
    Math.min(
      Math.ceil((box.width * FINER) / canvas.width),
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

// A copy of an SVG of the page, e.g. of the marks over a map or of a plot. The copy has the styles
// of the page as attributes and its texts as outlines. It is stretched to its box as on the page,
// and cut off at the box if the page does that.
function drawingOf(svg: SVGSVGElement, box: Box, fonts: PageFonts, isClipped: boolean): SVGElement {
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
      if (isLeftOut(child)) continue;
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
      // The width and the dashes of this line do not follow the zoom on the page. In the units of
      // the drawing they must be divided by its scale.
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

// The lines of a text as the page breaks them, each with its box
function textLines(node: Text): { text: string; box: DOMRect }[] {
  const text = node.textContent ?? '';
  const range = document.createRange();
  // The spaces before and after the text are not drawn, so they must not count for its place
  const start = text.length - text.trimStart().length;
  range.setStart(node, start);
  range.setEnd(node, text.trimEnd().length);
  const boxes = range.getClientRects();
  if (boxes.length <= 1)
    return boxes.length
      ? [{ text: text.replace(/\s+/g, ' ').trim(), box: range.getBoundingClientRect() }]
      : [];
  // The text is wrapped. Its words are sorted into lines by their height on the page.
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
