import type { PopoverProps } from '@mantine/core';

// The largest width of a menu that sets no width itself, and its distance from the edge of the
// window (px)
const WIDEST = 420;
const MARGIN = 12;

// The placement of a menu. It opens on the side of its button with more space, and is as high as
// the space allows, but at most `tallest` px. It is as wide as its longest item, at least as wide
// as its button, and stays within the window.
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
