// How the maps of a viewer are looked at. It is kept as the viewer shows another
// map of the same field.
import { useState } from 'react';
import { pixelRatio, type SkyFrame } from '@/shared/lib/sky';
import { useEscape } from '@/shared/ui/hooks/keys';
import type { Region } from './pixels';
import { rescale, useZoom, type KeptZoom } from './useZoom';

export interface MapLook {
  shape: [ny: number, nx: number];
  // Null: not known
  frame: SkyFrame | null;
  // The part of them shown
  zoom: ReturnType<typeof useZoom>;
  // One box of pixels (null: none)
  selection: Region | null;
  select: (box: Region | null) => void;
  // Whether a drag selects one
  isSelecting: boolean;
  setSelecting: (on: boolean) => void;
}

// kept: the selection as the viewer keeps it, if it does; keptZoom: the zoom as
// what several maps share it with does
export function useMapLook(
  shape: [ny: number, nx: number],
  frame: SkyFrame | null,
  kept?: { selection: Region | null; onSelection: (selection: Region | null) => void },
  keptZoom?: KeptZoom,
): MapLook {
  const [ny, nx] = shape;
  const zoom = useZoom(nx, ny, pixelRatio(frame), keptZoom);
  const [isSelecting, setSelecting] = useState(false);
  // With the size it is of, e.g. of a render made again at another
  const [own, setOwn] = useState<{ box: Region; of: [number, number] } | null>(null);
  const selection = kept ? kept.selection : own && rescale(own.box, own.of, [nx, ny]);
  const select = (box: Region | null) =>
    kept ? kept.onSelection(box) : setOwn(box && { box, of: [nx, ny] });
  useEscape(selection && (() => select(null)));
  return { shape, frame, zoom, selection, select, isSelecting, setSelecting };
}
