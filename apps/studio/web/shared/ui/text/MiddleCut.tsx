import clsx from 'clsx';
import { useLayoutEffect, useRef, useState } from 'react';
import styles from './MiddleCut.module.css';

// A text on one line that is cut in its middle with '…', e.g. 'NGC2347.V…cube.fits'. The ends stay,
// because the end of a file name often makes the difference. The text takes at most the width of
// its place and is cut again when that width changes. A cut text has the full text as its tooltip,
// unless there is a `title`, e.g. the path of the file.
export function MiddleCut({
  text,
  title,
  className,
}: {
  text: string;
  title?: string;
  className?: string;
}) {
  const ref = useRef<HTMLSpanElement>(null);
  const [shown, setShown] = useState(text);
  useLayoutEffect(() => {
    const element = ref.current!;
    const fit = () =>
      setShown(middleCut(text, contentWidth(element), getComputedStyle(element).font));
    fit();
    // Fit the text again when the fonts have been loaded, as they can arrive later
    let live = true;
    document.fonts.ready.then(() => live && fit());
    const observer = new ResizeObserver(fit);
    observer.observe(element);
    return () => {
      live = false;
      observer.disconnect();
    };
  }, [text]);
  return (
    <span
      ref={ref}
      className={clsx(styles.place, className)}
      title={title ?? (shown === text ? undefined : text)}
    >
      {/* The full text, with no height. It gives the element its largest width, and screen readers
          read it. */}
      <span className={styles.whole}>{text}</span>
      <span aria-hidden>{shown}</span>
    </span>
  );
}

// The width of the content of an element (px). clientWidth cannot be used, because it is rounded
// down, and a text that just fits would be cut.
function contentWidth(element: HTMLElement): number {
  const style = getComputedStyle(element);
  const sides = ['paddingLeft', 'paddingRight', 'borderLeftWidth', 'borderRightWidth'] as const;
  return (
    element.getBoundingClientRect().width -
    sides.reduce((sum, side) => sum + parseFloat(style[side]), 0)
  );
}

// The longest version of a text that fits a width (px), with '…' in the middle. `font` is a CSS
// font.
function middleCut(text: string, width: number, font: string): string {
  // The browser and the canvas measure a text with less than half a pixel of difference
  const room = width + 0.5;
  if (widthOf(text, font) <= room) return text;
  // The largest number of characters that fits, which can be 0
  let [fit, over] = [0, text.length];
  while (over - fit > 1) {
    const count = Math.floor((fit + over) / 2);
    if (widthOf(keptOf(text, count), font) <= room) fit = count;
    else over = count;
  }
  return keptOf(text, fit);
}

// A text shortened to a number of characters. The first half is taken from the start and the rest
// from the end.
function keptOf(text: string, count: number): string {
  const start = Math.floor(count / 2);
  return `${text.slice(0, start)}…${text.slice(text.length - (count - start))}`;
}

let context: CanvasRenderingContext2D | null = null;

function widthOf(text: string, font: string): number {
  context ??= document.createElement('canvas').getContext('2d')!;
  context.font = font;
  return context.measureText(text).width;
}
