// The parts of the SVG of a figure.
const SVG = 'http://www.w3.org/2000/svg';

export type Box = {
  x: number;
  y: number;
  width: number;
  height: number;
};

// What a figure leaves out of what it shows: what marks itself so, e.g. a
// handle that is dragged
export const isLeftOut = (element: Element): boolean => element.matches('[data-export="skip"]');

// An element, of its attributes
export function shape(name: string, attributes: Record<string, string | number>): SVGElement {
  const element = document.createElementNS(SVG, name);
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, String(value));
  return element;
}

// An SVG of a size, with a namespace of its own, as a file needs
export function newSvg(width: number, height: number): SVGSVGElement {
  const svg = shape('svg', { width, height, viewBox: `0 0 ${width} ${height}` });
  svg.setAttribute('xmlns', SVG);
  return svg as SVGSVGElement;
}
