import clsx from 'clsx';
import { useLayoutEffect, useRef, useState } from 'react';
import styles from './MiddleCut.module.css';

// Text cut in its middle, with '…', to the width its place gives it, e.g.
// the name of a file, whose end tells it from others alike
// ('NGC2347.V…cube.fits'). It is never wrapped: as wide as all of it,
// at most (e.g. a tag), or as wide as its place (e.g. the rest of a row);
// cut again as that width changes. Its title is all of it once it is cut,
// unless one is given (e.g. the path of a file, always).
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
    // (again once the fonts are in: those of the page may come after it)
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
      {/* All of it, of no height: it makes the place as wide as all of it,
          at most, and is what is read aloud */}
      <span className={styles.whole}>{text}</span>
      <span aria-hidden>{shown}</span>
    </span>
  );
}

// The width of the content of an element (px), not rounded down, as
// clientWidth is: a text as wide as its place is not cut (e.g. a part of
// a line as wide as all of it)
function contentWidth(element: HTMLElement): number {
  const style = getComputedStyle(element);
  const sides = ['paddingLeft', 'paddingRight', 'borderLeftWidth', 'borderRightWidth'] as const;
  return (
    element.getBoundingClientRect().width -
    sides.reduce((sum, side) => sum + parseFloat(style[side]), 0)
  );
}

// The most of a text, its start and its end with '…' between them, that
// is at most a width (px) in a font (as CSS gives it)
function middleCut(text: string, width: number, font: string): string {
  // (within half a pixel: the widths of the page and of the canvas differ
  // by less)
  const room = width + 0.5;
  if (widthOf(text, font) <= room) return text;
  // (the most characters kept that fit; '…' alone, if none)
  let [fit, over] = [0, text.length];
  while (over - fit > 1) {
    const count = Math.floor((fit + over) / 2);
    if (widthOf(keptOf(text, count), font) <= room) fit = count;
    else over = count;
  }
  return keptOf(text, fit);
}

// (of a text, a count of characters: half of its start, half of its end,
// one more of the end if odd)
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
