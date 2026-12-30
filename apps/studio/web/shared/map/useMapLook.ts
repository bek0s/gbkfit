// How the user looks at the maps of a viewer: the zoom, the selected box, and whether a drag
// selects a box. This stays the same when the viewer shows another map of the same field.
import { useState } from 'react';
import { pixelRatio, type SkyFrame } from '@/shared/lib/sky';
import { useEscape } from '@/shared/ui/hooks/keys';
import type { Region } from './pixels';
import { rescale, useZoom, type KeptZoom } from './useZoom';

export interface MapLook {
  shape: [ny: number, nx: number];
  // null if the pixels of the map on the sky are not known
  frame: SkyFrame | null;
  // The shown part of the maps
  zoom: ReturnType<typeof useZoom>;
  // The selected box of pixels; null if there is none
  selection: Region | null;
  select: (box: Region | null) => void;
  // Whether a drag selects a box
  isSelecting: boolean;
  setSelecting: (on: boolean) => void;
}

// The look of the maps of a viewer. A viewer that keeps the selection itself gives it as `kept`.
// Several maps that share one zoom give it as `keptZoom`.
export function useMapLook(
  shape: [ny: number, nx: number],
  frame: SkyFrame | null,
  kept?: { selection: Region | null; onSelection: (selection: Region | null) => void },
  keptZoom?: KeptZoom,
): MapLook {
  const [ny, nx] = shape;
  const zoom = useZoom(nx, ny, pixelRatio(frame), keptZoom);
  const [isSelecting, setSelecting] = useState(false);
  // The box is kept with the size of its map, because a render can be made again at another size
  const [own, setOwn] = useState<{ box: Region; of: [number, number] } | null>(null);
  const selection = kept ? kept.selection : own && rescale(own.box, own.of, [nx, ny]);
  const select = (box: Region | null) =>
    kept ? kept.onSelection(box) : setOwn(box && { box, of: [nx, ny] });
  useEscape(selection && (() => select(null)));
  return { shape, frame, zoom, selection, select, isSelecting, setSelecting };
}
