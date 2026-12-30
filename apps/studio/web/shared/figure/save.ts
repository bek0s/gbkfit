// Saves a view of the page as a figure for a paper. The texts are saved as outlines, so that they
// look the same everywhere. In a PDF the lines and the texts are sharp at every size, and the maps
// are pictures. An element with data-export="skip" is left out, and one with data-export="only"
// appears in the figure alone.
import { jsPDF } from 'jspdf';
import { svg2pdf } from 'svg2pdf.js';
import { save } from '@/shared/lib/save';
import { drawn, type DrawnFigure } from './drawn';
import { pageFonts } from './fonts';
import { onPaper } from './paper';

// How much finer a PNG is than the page
const PNG_SCALE = 2;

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

// The PDF is as large as the view on the page. CSS has 96 pixels to the inch, so a pixel is 0.75
// points.
export async function savePdf(view: HTMLElement, name: string): Promise<void> {
  const { svg, width, height } = await figureOf(view);
  const [w, h] = [width * 0.75, height * 0.75];
  const pdf = new jsPDF({
    unit: 'pt',
    format: [w, h],
    orientation: w > h ? 'landscape' : 'portrait',
    compress: true,
  });
  // svg2pdf can only read an SVG that is on the page, so the SVG is put there out of sight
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

async function figureOf(view: HTMLElement): Promise<DrawnFigure> {
  const fonts = await pageFonts(view);
  return onPaper(view, () => drawn(view, fonts));
}
