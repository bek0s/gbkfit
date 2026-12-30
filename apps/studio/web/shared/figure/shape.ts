// Helpers to build the SVG of a figure.
const SVG = 'http://www.w3.org/2000/svg';

export type Box = {
  x: number;
  y: number;
  width: number;
  height: number;
};

// Whether an element asks to be left out of figures, e.g. a handle that can be dragged
export const isLeftOut = (element: Element): boolean => element.matches('[data-export="skip"]');

// An SVG element with attributes
export function shape(name: string, attributes: Record<string, string | number>): SVGElement {
  const element = document.createElementNS(SVG, name);
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, String(value));
  return element;
}

// An empty SVG of a size. The namespace is needed in a file.
export function newSvg(width: number, height: number): SVGSVGElement {
  const svg = shape('svg', { width, height, viewBox: `0 0 ${width} ${height}` });
  svg.setAttribute('xmlns', SVG);
  return svg as SVGSVGElement;
}
