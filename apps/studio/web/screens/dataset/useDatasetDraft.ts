// The hooks of the dataset screen: a draft resolved against the server's
// descriptions of its files, its problems, a draft as the user edits it
// (with its history), and the preparation of its files.
import { useDebouncedValue } from '@mantine/hooks';
import { useMutation, useQuery } from '@tanstack/react-query';
import { useEffect, useMemo, useRef, useState } from 'react';
import { sameAxes } from '@/entities/dataset/arrays';
import { newDraft, usedSlots, type Draft } from '@/entities/dataset/draft';
import { useDataFiles } from '@/entities/dataset/files';
import type { FileArray, Item } from '@/entities/dataset/item';
import { KINDS, type Kind } from '@/entities/dataset/kinds';
import { datasetOptions } from '@/entities/dataset/options';
import { NO_EDITS, type Edits } from '@/entities/dataset/prepEdits';
import { errorsMadeFrom, type PrepRequest } from '@/entities/dataset/preparation';
import { pagePath, problemsOf } from '@/entities/dataset/problems';
import {
  arraysOf,
  footprintOf,
  isReading,
  planeToChoose,
  type Resolved,
} from '@/entities/dataset/resolved';
import { NO_SPECTRAL, restOf, type Spectral } from '@/entities/dataset/spectralAxis';
import { useKindInfo } from '@/entities/dataset/useKindInfo';
import { useDefs } from '@/entities/library/queries';
import { titleOf } from '@/entities/library/schema';
import { useHistory } from '@/features/drafts/useHistory';
import { call } from '@/shared/api/client';
import type { DataArray, Preparation, PreparationRequest, Reading } from '@/shared/api/contract';
import { useDatasetCheck, useDatasetValuesCheck } from '@/shared/api/queries';
import { preparationsQuery } from '@/shared/api/streamed';
import { newId } from '@/shared/lib/ids';
import { hasError, type Problem } from '@/shared/lib/problems';
import { isSame } from '@/shared/lib/same';

// The library's title of a type of dataset (e.g. "Pixel spectra (cube)");
// null of none
export function useDatasetTitle(type: unknown): string | null {
  const defs = useDefs();
  return typeof type === 'string' ? titleOf(defs, 'dataset', type) : null;
}

// A draft with the arrays of the files of its items, as the server
// describes them, and how the data of its first item are read (by those
// descriptions and by the views of its cube): the convention of
// velocities given, of a cube the kind, the unit and the medium of its axis
// and its rest, and the unit of its values given (each as it is typed:
// once it has stood a while, not at each key, which would read the files
// again at each). The files of each item are described with the unit
// given of it; those of maps, an array of several images as the first
// of them, whose header is that of all.
export function useResolved(kind: Kind, draft: Draft): Resolved {
  const info = useKindInfo(kind);
  const items = Object.entries(draft.items);
  const cube = kind === 'cube';
  const plane = KINDS[kind].ndim === 2 ? 0 : null;
  const [rest] = useDebouncedValue(cube ? restOf(draft.spectral) : null, TYPED_MS);
  const [units] = useDebouncedValue(
    JSON.stringify(
      items.map(([key, item]) => [key, [item.files.data?.file ?? null, item.unit.trim() || null]]),
    ),
    TYPED_MS,
  );
  const { convention, kind: spectralKind, axisUnit, medium } = draft.spectral;
  const base = useMemo<Reading>(
    () => ({
      spectral: {
        rest,
        convention,
        ...(cube ? { kind: spectralKind, unit: axisUnit || null, medium } : {}),
      },
      unit: null,
      plane,
    }),
    [rest, convention, cube, spectralKind, axisUnit, medium, plane],
  );
  // (the reading of each item: a unit that has stood is of the file it was
  // given of)
  const readings = useMemo(() => {
    const given = new Map(JSON.parse(units) as [string, [string | null, string | null]][]);
    return new Map(
      Object.entries(draft.items).map(([key, item]) => {
        const [file, unit] = given.get(key) ?? [null, null];
        return [key, { ...base, unit: file === (item.files.data?.file ?? null) ? unit : null }];
      }),
    );
  }, [units, base, draft.items]);
  const readingOf = (key: string): Reading => readings.get(key) ?? base;
  const known = useDataFiles([
    ...items.flatMap(([key, item]) =>
      Object.values(item.files).map(({ file }) => ({ file, reading: readingOf(key) })),
    ),
    ...(draft.footprint ? [{ file: draft.footprint.file, reading: base }] : []),
  ]);
  const firstUnit = items.length > 0 ? (readingOf(items[0][0]).unit ?? null) : null;
  const reading = useMemo<Reading>(() => ({ ...base, unit: firstUnit }), [base, firstUnit]);
  const arrays = Object.fromEntries(
    items.map(([key, item]) => [
      key,
      arraysOf(item, (file) => known(file, readingOf(key)), KINDS[kind].ndim),
    ]),
  );
  const footprint = footprintOf(draft.footprint, (file) => known(file, base));
  return { kind, slots: info ? usedSlots(info, draft) : [], draft, arrays, footprint, reading };
}

// (how long a value typed stands before it is used, ms)
const TYPED_MS = 600;

// The problems of a draft resolved (of the project, its files relative to
// it): those of what is given (see problemsOf), and those the library
// finds of how its files fit together (see useDatasetCheck), once every
// file is described and each item has its data (none if not checked); and
// of its values, which are then read, if asked (values)
export function useDatasetProblems(
  project: string,
  resolved: Resolved,
  checked = true,
  values = false,
): Problem[] {
  const { kind, slots, draft, arrays } = resolved;
  const chosen = ({ key }: { key: string }) =>
    draft.items[key].files.data !== undefined &&
    !planeToChoose(draft.items[key].files.data, arrays[key]?.found.data);
  const ready = checked && !isReading(resolved) && slots.every(chosen);
  const options = ready ? datasetOptions(resolved, project) : undefined;
  const check = useDatasetCheck(project, options);
  const own = checked ? problemsOf(resolved) : [];
  // (errors that prep is to make are not missing)
  const isMade = errorsMadeFrom(resolved) !== null;
  const ofFiles = ready
    ? (check.data ?? []).filter(
        ({ severity, path }) => !(isMade && severity === 'warning' && path.join('.') === 'error'),
      )
    : [];
  const sound =
    check.data !== undefined && !check.isPlaceholderData && !hasError([...own, ...ofFiles]);
  const ofValues = useDatasetValuesCheck(project, values && sound ? options : undefined).data ?? [];
  return [
    ...own,
    ...[...ofFiles, ...ofValues].map(({ severity, path, message }) => ({
      severity,
      path: pagePath(kind, path),
      message,
    })),
  ];
}

// A draft of a kind as the user edits it, with its history
export interface DraftState {
  kind: Kind;
  draft: Draft;
  // Another kind: a new draft of it
  setKind: (kind: Kind) => void;
  setItem: (key: string, item: Item) => void;
  removeItem: (key: string) => void;
  setSpectral: (spectral: Spectral) => void;
  setEdits: (edits: Edits) => void;
  setFootprint: (footprint: FileArray | undefined) => void;
  // What was said of the files before, of the new ones too (see
  // useKeptOver): no step of the history
  keepOver: (said: Pick<Draft, 'spectral' | 'edits'>) => void;
  undo: () => void;
  redo: () => void;
  canUndo: boolean;
  canRedo: boolean;
}

export function useDraftState(startKind: Kind, startDraft: Draft): DraftState {
  const [start] = useState({ kind: startKind, draft: startDraft });
  const { value, edit, fill, undo, redo, canUndo, canRedo } = useHistory(start, isSame);
  const { kind, draft } = value ?? start;
  const change = (next: (draft: Draft) => Draft) =>
    edit(({ kind, draft }) => ({ kind, draft: next(draft) }));
  return {
    kind,
    draft,
    setKind: (next) => next !== kind && edit(() => ({ kind: next, draft: newDraft(next) })),
    setItem: (key, item) =>
      change((now) => {
        const next = withItems(now, { ...now.items, [key]: item });
        // (errors of a file: none made from the noise)
        return item.files.error !== undefined && next.edits.noise
          ? { ...next, edits: { ...next.edits, noise: false } }
          : next;
      }),
    removeItem: (key) =>
      change((now) => {
        const { [key]: _gone, ...items } = now.items;
        return withItems(now, items);
      }),
    setSpectral: (spectral) => change((now) => ({ ...now, spectral })),
    setEdits: (edits) => change((now) => ({ ...now, edits })),
    setFootprint: (footprint) => change((now) => ({ ...now, footprint })),
    keepOver: (said) => fill(({ kind, draft }) => ({ kind, draft: { ...draft, ...said } })),
    undo,
    redo,
    canUndo,
    canRedo,
  };
}

// The data of the items of a draft (the file, the array and the plane of
// each), as a key: what its preparations and the selections of its view are
// of
export function dataKey(items: Record<string, Item>): string {
  return JSON.stringify(
    Object.entries(items).map(([key, item]) => [
      key,
      item.files.data?.file ?? null,
      item.files.data?.array ?? null,
      item.files.data?.plane ?? null,
    ]),
  );
}

// A draft with other items. Its spectral axis, its edits and its footprint
// are of the data of its items (what their headers leave to say, their
// pixels and channels): if the data of an item are another file or array,
// or go, they start again, so that nothing said of one file is taken for
// another, until the new file is known to have the same axes (see
// useKeptOver; an item added keeps them, and so does another plane of the
// array: its header and its pixels are the same).
function withItems(now: Draft, items: Record<string, Item>): Draft {
  const changed = Object.entries(now.items).some(([key, item]) => {
    const before = item.files.data;
    const after = items[key]?.files.data;
    return before !== undefined && (after?.file !== before.file || after?.array !== before.array);
  });
  return changed ? { items, spectral: NO_SPECTRAL, edits: NO_EDITS } : { ...now, items };
}

// Keeps the spectral axis and the edits of a draft as its data become
// another file (or array) of the same axes, e.g. the same cube without its
// continuum: withItems starts them again, and they come back once the new
// file is described (see sameAxes)
export function useKeptOver({ keepOver }: DraftState, { draft, arrays }: Resolved) {
  const items = Object.entries(draft.items);
  const found = items.map(([key]) => arrays[key]?.found.data).find((data) => data !== undefined);
  const key = JSON.stringify(
    items.map(([key, item]) => [
      key,
      item.files.data?.file ?? null,
      item.files.data?.array ?? null,
    ]),
  );
  const last = useRef<{ key: string; array: DataArray; spectral: Spectral; edits: Edits } | null>(
    null,
  );
  const { spectral, edits } = draft;
  useEffect(() => {
    if (!found) return;
    const before = last.current;
    last.current = { key, array: found, spectral, edits };
    if (
      before === null ||
      before.key === key ||
      spectral !== NO_SPECTRAL ||
      edits !== NO_EDITS ||
      !sameAxes(before.array, found)
    )
      return;
    keepOver({ spectral: before.spectral, edits: before.edits });
    // oxlint-disable-next-line react-hooks/exhaustive-deps -- as the data or what is said of them change
  }, [key, found, spectral, edits]);
}

// The files that the screen prepares: the request (to tell whether it is
// still that of the edits), and how it goes, as the events tell; of the data
// it was started for (see dataKey): of other data, none
export function usePreparing(project: string, of: string) {
  const start = useMutation({
    mutationFn: (body: PreparationRequest) => call('post', '/preparations', { body }),
  });
  const [begun, setBegun] = useState<{ first: Preparation; key: string; of: string } | null>(null);
  const started = begun?.of === of ? begun : null;
  const now = useQuery(preparationsQuery).data?.find(({ id }) => id === started?.first.id);
  // (what the server answered can be here before what it tells)
  const preparation = now ?? started?.first;
  const prepare = (request: PrepRequest, isPreview: boolean) => {
    const key = requestKey(request);
    start.mutate(
      { ...request, request_id: newId(), project, is_preview: isPreview },
      { onSuccess: (first) => setBegun({ first, key, of }) },
    );
  };
  return {
    prepare,
    preparation,
    key: started?.key ?? null,
    running: start.isPending || preparation?.state === 'queued' || preparation?.state === 'running',
    error:
      start.error?.message ?? (preparation?.state === 'failed' ? lastWords(preparation, 6) : null),
  };
}

export function requestKey(request: PrepRequest): string {
  return JSON.stringify(request);
}

// The last lines of what a preparation that failed wrote, and why it did
function lastWords({ log_end: log, problem }: Preparation, count: number): string {
  const text = problem === null || log.includes(problem) ? log : `${log}\n${problem}`;
  return text.trim().split('\n').slice(-count).join('\n');
}
