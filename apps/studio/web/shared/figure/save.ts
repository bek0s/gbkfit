// A view of the page saved as a figure for paper: its text as outlines, so
// that it is the same wherever it is opened. In a PNG it is twice as fine as
// on the page; in a PDF its lines and text stay sharp at any size, and its
// maps are pictures. What a view does not show of itself is left out (marked
// data-export="skip"), and what is of the figure alone put in (marked
// data-export="only").
import { jsPDF } from 'jspdf';
import { svg2pdf } from 'svg2pdf.js';
import { save } from '@/shared/lib/save';
import { drawn, type Figure } from './drawn';
import { pageFonts } from './fonts';
import { onPaper } from './paper';

// How much finer than the page a PNG is
const PNG_SCALE = 2;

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

async function figureOf(view: HTMLElement): Promise<Figure> {
  const fonts = await pageFonts(view);
  return onPaper(view, () => drawn(view, fonts));
}
