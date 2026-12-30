import { useEffect, useRef } from 'react';
import { sameAxes } from '@/entities/dataset/arrays';
import { NO_EDITS, type PrepEdits } from '@/entities/dataset/prepEdits';
import type { Resolved } from '@/entities/dataset/resolved';
import { NO_SPECTRAL, type Spectral } from '@/entities/dataset/spectralAxis';
import type { DataArray } from '@/shared/api/contract';
import type { DraftState } from './useDraftState';

// Keeps the spectral axis and the edits of a draft when the data come from another file or array
// with the same axes, e.g. the same cube without its continuum. withItem resets them, because the
// axes of the new file are not known yet. This hook sets them again once the file is described and
// its axes are the same.
export function useKeptOver({ keepOver }: DraftState, { draft, arrays }: Resolved) {
  const { spectral, edits } = draft;
  const items = Object.entries(draft.items);
  const array = items.map(([key]) => arrays[key]?.found.data).find((data) => data !== undefined);
  const source = JSON.stringify(
    items.map(([key, { files }]) => [key, files.data?.file ?? null, files.data?.array ?? null]),
  );
  const last = useRef<{ source: string; array: DataArray; spectral: Spectral; edits: PrepEdits }>(
    null,
  );
  useEffect(() => {
    if (!array) return;
    const before = last.current;
    last.current = { source, array, spectral, edits };
    const isStartedAgain =
      before !== null && before.source !== source && spectral === NO_SPECTRAL && edits === NO_EDITS;
    if (isStartedAgain && sameAxes(before.array, array))
      keepOver({ spectral: before.spectral, edits: before.edits });
    // oxlint-disable-next-line react-hooks/exhaustive-deps -- `keepOver` is another function at each render
  }, [source, array, spectral, edits]);
}
