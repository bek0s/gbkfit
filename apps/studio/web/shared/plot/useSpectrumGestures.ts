// What the pointer does on a spectrum. A click picks the nearest channel, a drag
// selects a band of them, the wheel zooms about one, and the right button opens a
// menu of what can be done there.
import { useRef, useState, type MouseEvent, type PointerEvent, type RefObject } from 'react';
import type { MenuEntry } from '@/shared/ui/overlay/entries';
import { useWheel } from '@/shared/ui/hooks/useWheel';
import type { Band } from './channels';

// Each is left out if it is not given
export interface SpectrumGestures {
  onPick?: (channel: number) => void;
  onSelect?: (band: Band) => void;
  // By a factor: above 1 in, below 1 out
  onZoom?: (channel: number, factor: number) => void;
  menu?: (channel: number) => MenuEntry[];
}

// How far the pointer moves (px) before a click is a drag, and how much a step
// of the wheel zooms
const DRAG = 4;
const STEP = 1.25;

const bandOf = (a: number, b: number): Band => [Math.min(a, b), Math.max(a, b)];

export function useSpectrumGestures(
  svg: RefObject<SVGSVGElement | null>,
  channelAt: (clientX: number) => number,
  { onPick, onSelect, onZoom, menu }: SpectrumGestures,
) {
  const press = useRef<{ channel: number; at: number } | null>(null);
  // The band drawn so far
  const [drawn, setDrawn] = useState<Band | null>(null);
  // Where the menu is open, in the box of the plot
  const [opened, setOpened] = useState<{ at: [number, number]; entries: MenuEntry[] } | null>(null);
  const end = () => {
    press.current = null;
    setDrawn(null);
  };
  useWheel(
    svg,
    onZoom && ((event) => onZoom(channelAt(event.clientX), event.deltaY < 0 ? STEP : 1 / STEP)),
  );
  const handlers = {
    onPointerDown: (event: PointerEvent) => {
      if (event.button !== 0) return;
      event.currentTarget.setPointerCapture(event.pointerId);
      press.current = { channel: channelAt(event.clientX), at: event.clientX };
    },
    onPointerMove: (event: PointerEvent) => {
      const from = press.current;
      if (from === null || onSelect === undefined) return;
      if (drawn !== null || Math.abs(event.clientX - from.at) > DRAG)
        setDrawn(bandOf(from.channel, channelAt(event.clientX)));
    },
    onPointerUp: (event: PointerEvent) => {
      const from = press.current;
      if (from === null) return;
      // (where the pointer is let go: the band drawn may lag behind it)
      const now = channelAt(event.clientX);
      if (drawn !== null) onSelect?.(bandOf(from.channel, now));
      else onPick?.(now);
      end();
    },
    onPointerCancel: end,
    onContextMenu: (event: MouseEvent) => {
      const entries = menu?.(channelAt(event.clientX)) ?? [];
      if (entries.length === 0) return;
      event.preventDefault();
      const box = event.currentTarget.getBoundingClientRect();
      setOpened({ at: [event.clientX - box.left, event.clientY - box.top], entries });
    },
  };
  return { drawn, opened, close: () => setOpened(null), handlers };
}
