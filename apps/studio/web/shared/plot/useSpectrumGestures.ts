// What the pointer does on a spectrum. A click picks the nearest channel. A drag selects a band of
// channels. The wheel zooms about a channel. The right button opens a menu.
import { useRef, useState, type MouseEvent, type PointerEvent, type RefObject } from 'react';
import type { MenuEntry } from '@/shared/ui/overlay/entries';
import { useWheel } from '@/shared/ui/hooks/useWheel';
import type { Band } from './channels';

// The function for each gesture. A gesture without a function does nothing.
export interface SpectrumGestures {
  onPick?: (channel: number) => void;
  onSelect?: (band: Band) => void;
  // A factor above 1 zooms in, and a factor below 1 zooms out
  onZoom?: (channel: number, factor: number) => void;
  menu?: (channel: number) => MenuEntry[];
}

// The distance in px that the pointer must move for a press to be a drag, and the zoom of one step
// of the wheel
const DRAG = 4;
const STEP = 1.25;

const bandOf = (a: number, b: number): Band => [Math.min(a, b), Math.max(a, b)];

export function useSpectrumGestures(
  svg: RefObject<SVGSVGElement | null>,
  channelAt: (clientX: number) => number,
  { onPick, onSelect, onZoom, menu }: SpectrumGestures,
) {
  const press = useRef<{ channel: number; at: number } | null>(null);
  // The band that is being drawn
  const [drawn, setDrawn] = useState<Band | null>(null);
  // The place of the open menu in the box of the plot, and its entries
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
      // The band ends where the pointer is let go. The drawn band may not have reached that place
      // yet.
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
