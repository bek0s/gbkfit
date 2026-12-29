import type { PopoverProps } from '@mantine/core';

// The widest a menu is, unless it is given a width, and its room to the edge
// of the window (px)
const WIDEST = 420;
const MARGIN = 12;

// A menu on the side of its button with the more room, and as tall as that
// room lets it be, or at most `tallest` px. It is as wide as its items, one
// a line, but at least as wide as its button, and within the window.
export function fittedTo(tallest: number): PopoverProps['middlewares'] {
  return {
    flip: true,
    shift: true,
    size: {
      apply: ({ availableHeight, availableWidth, elements, rects }) => {
        const height = Math.max(140, Math.min(tallest, availableHeight - MARGIN));
        const width = Math.max(200, Math.min(WIDEST, availableWidth - MARGIN));
        elements.floating.style.maxHeight = `${height}px`;
        elements.floating.style.minWidth = `${Math.round(rects.reference.width)}px`;
        elements.floating.style.maxWidth = `${width}px`;
      },
    },
  };
}
