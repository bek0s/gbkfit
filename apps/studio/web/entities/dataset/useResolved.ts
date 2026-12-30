import { useDebouncedValue } from '@mantine/hooks';
import { useMemo } from 'react';
import type { Reading } from '@/shared/api/contract';
import { usedSlots, type DatasetDraft } from './draft';
import { useDataFiles } from './files';
import type { DatasetItem } from './item';
import { KINDS, type DatasetKind } from './kinds';
import { arraysOf, footprintOf, type Resolved } from './resolved';
import { restOf } from './spectralAxis';
import { useKindInfo } from './useKindInfo';

// How long the page waits after the last typed character (ms), because every new reading reads the
// files again
const TYPED_MS = 600;

// A draft with the descriptions of its files, and the reading of the data of its first item
export function useResolved(kind: DatasetKind, draft: DatasetDraft): Resolved {
  const info = useKindInfo(kind);
  const { ndim } = KINDS[kind];
  const items = Object.entries(draft.items);
  const { shared, readingOf } = useReadings(kind, draft);
  const known = useDataFiles([
    ...items.flatMap(([key, item]) =>
      Object.values(item.files).map(({ file }) => ({ file, reading: readingOf(key) })),
    ),
    ...(draft.footprint ? [{ file: draft.footprint.file, reading: shared }] : []),
  ]);
  const unit = items.length > 0 ? (readingOf(items[0][0]).unit ?? null) : null;
  const reading = useMemo<Reading>(() => ({ ...shared, unit }), [shared, unit]);
  return {
    kind,
    slots: info ? usedSlots(info, draft) : [],
    draft,
    arrays: Object.fromEntries(
      items.map(([key, item]) => [
        key,
        arraysOf(item, (file) => known(file, readingOf(key)), ndim),
      ]),
    ),
    footprint: footprintOf(draft.footprint, (file) => known(file, shared)),
    reading,
  };
}

// How the files of a draft are read. The spectral options are the same for all files. The unit is
// that of each item. If a map has several images, the first is read, because the header is the same
// for all.
function useReadings(kind: DatasetKind, { items, spectral }: DatasetDraft) {
  const isCube = kind === 'cube';
  const plane = KINDS[kind].ndim === 2 ? 0 : null;
  const { convention, kind: axisKind, axisUnit, medium } = spectral;
  const [rest] = useDebouncedValue(isCube ? restOf(spectral) : null, TYPED_MS);
  const shared = useMemo<Reading>(
    () => ({
      spectral: {
        rest,
        convention,
        ...(isCube ? { kind: axisKind, unit: axisUnit || null, medium } : {}),
      },
      unit: null,
      plane,
    }),
    [rest, convention, isCube, axisKind, axisUnit, medium, plane],
  );

  // The units as a text, which is equal as long as the units are equal
  const [typed] = useDebouncedValue(JSON.stringify(unitsOf(items)), TYPED_MS);
  const readings = useMemo(() => {
    const units = JSON.parse(typed) as ReturnType<typeof unitsOf>;
    return new Map(
      Object.entries(items).map(([key, item]) => {
        // A unit that was typed for the previous file is not used
        const isOfFile = units[key]?.file === dataFileOf(item);
        return [key, { ...shared, unit: isOfFile ? units[key].unit : null }];
      }),
    );
  }, [typed, shared, items]);
  return { shared, readingOf: (key: string): Reading => readings.get(key) ?? shared };
}

const dataFileOf = (item: DatasetItem) => item.files.data?.file ?? null;

// The unit of each item, with the file that it was typed for
const unitsOf = (items: DatasetDraft['items']) =>
  Object.fromEntries(
    Object.entries(items).map(([key, item]) => [
      key,
      { file: dataFileOf(item), unit: item.unit.trim() || null },
    ]),
  );
