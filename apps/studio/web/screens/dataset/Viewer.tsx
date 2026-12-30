// The view of a dataset: its cube (see CubeViewer) or its maps (see
// MapsViewer), as large as the screen allows, or what stops them from
// showing (no data yet, data being read, data of the wrong kind); or the
// header of its data, as it is in the file (see HeaderView). The edits of
// a new dataset show over its data: the crop outlined, a handle at each of
// its corners, and the values left out blank.
import { useMemo, useRef, type ReactNode } from 'react';
import { arrayLabel, imagesOf, kept } from '@/entities/dataset/arrays';
import { ROLES, type DatasetItem } from '@/entities/dataset/item';
import { KINDS, slotName } from '@/entities/dataset/kinds';
import {
  cropRegion,
  hasEdits,
  keptValues,
  typedRangeOf,
  type PrepEdits,
} from '@/entities/dataset/prepEdits';
import {
  NO_ARRAYS,
  planeToChoose,
  arraySourceOf,
  type Arrays,
  type Resolved,
} from '@/entities/dataset/resolved';
import { useMapsOfFiles } from '@/entities/dataset/queries';
import { ofData } from '@/entities/evaluation/queries';
import { CubeViewer } from '@/features/viewers/CubeViewer';
import type { Layer } from '@/features/viewers/layers';
import { MapsViewer, type MapItem } from '@/features/viewers/MapsViewer';
import type { DataArray, DatasetSource, Reading } from '@/shared/api/contract';
import { frameOf } from '@/shared/lib/sky';
import { type Region } from '@/shared/map/pixels';
import { Empty } from '@/shared/ui/state/Empty';
import { HeaderView, type HeaderSource } from './HeaderView';

export interface Selection {
  region: Region | null;
  band: [number, number] | null;
}

export const NO_SELECTION: Selection = { region: null, band: null };

export function DatasetViewer({
  resolved,
  dataset,
  edits,
  onCrop,
  selection,
  onSelection,
  start,
  tools,
}: {
  resolved: Resolved;
  // The dataset as it stands, whose maps are of its values as a fit has
  // them (null: it has an error, or is being read; of its files, then)
  dataset: DatasetSource | null;
  // The edits to show over the data (none: the data as they are)
  edits: PrepEdits | null;
  // Sets their crop on the map (none: it is not set here)
  onCrop?: (crop: Region) => void;
  selection: Selection;
  onSelection: (selection: Selection) => void;
  // The key of the map shown first, of several (none: the first)
  start?: string;
  // What the tools begin with (e.g. original or prepared)
  tools?: ReactNode;
}) {
  const { kind, slots, draft, arrays } = resolved;
  const info = KINDS[kind];
  const shown = slots.filter((slot) => {
    const data = arrays[slot.key]?.found.data;
    return (
      data !== undefined &&
      kept(data).length === info.ndim &&
      !planeToChoose(draft.items[slot.key].files.data, data)
    );
  });
  const shape = shown.length > 0 ? kept(arrays[shown[0].key].found.data!) : null;
  // (maps of another shape than the first are not shown)
  const fitting = shown.filter(
    (slot) => kept(arrays[slot.key].found.data!).join() === shape?.join(),
  );
  const out = useLeftOut(
    resolved,
    fitting.map((slot) => slot.key),
    edits,
  );
  // (the header of the data of each item read)
  const sources: HeaderSource[] = slots.flatMap((slot) => {
    const data = arrays[slot.key]?.found.data;
    const file = draft.items[slot.key].files.data?.file;
    return data && file
      ? [{ key: slot.key, title: slotName(slot), path: file, hdu: data.index }]
      : [];
  });
  const texts =
    sources.length > 0
      ? [{ key: 'header', title: 'Header', content: <HeaderView sources={sources} /> }]
      : [];
  if (shape === null) return <NoData resolved={resolved} />;
  if (kind === 'cube') {
    const key = shown[0].key;
    const crop = edits && cropRegion(edits, shape);
    const channels = edits && typedRangeOf(edits.channels, shape[2]);
    return (
      <CubeViewer
        key={`${draft.items[key].files.data!.file}:${arrays[key].found.data!.index}`}
        layers={layersOf(draft.items[key], arrays[key], resolved.reading)}
        frame={frameOn(arrays[key].found.data)}
        shape={shape}
        selection={selection.region}
        band={selection.band}
        onSelection={(region) => onSelection({ ...selection, region })}
        onBand={(band) => onSelection({ ...selection, band })}
        crop={crop}
        onCrop={onCrop}
        cropChannels={channels}
        kept={edits ? keptValues(edits, key) : null}
        beam={arrays[key].found.data}
        texts={texts}
        tools={tools}
        dataset={dataset}
      />
    );
  }
  const maps: MapItem[] = fitting.map((slot) => ({
    key: slot.key,
    title: slotName(slot),
    colours: slot.colours,
    layers: layersOf(draft.items[slot.key], arrays[slot.key], null),
  }));
  const first = arrays[fitting[0].key]?.found.data;
  return (
    <MapsViewer
      frame={frameOn(first)}
      key={maps.map(({ key }) => `${key}:${draft.items[key].files.data!.file}`).join()}
      maps={maps}
      shape={shape as [number, number]}
      selection={selection.region}
      onSelection={(region) => onSelection({ ...selection, region })}
      crop={edits && cropRegion(edits, shape)}
      onCrop={onCrop}
      start={start}
      out={out}
      dataset={dataset}
      beam={first}
      texts={texts}
      tools={tools}
    />
  );
}

// The arrays of an item to look at: its data, and its errors and mask of
// files (once described), read so (null: as their headers say)
function layersOf(item: DatasetItem, arrays: Arrays, reading: Reading | null): Layer[] {
  return ROLES.flatMap(({ role, title }) => {
    const chosen = item.files[role];
    const array = arrays.found[role];
    if (!chosen || !array || planeToChoose(chosen, array)) return [];
    return [
      {
        key: role,
        title,
        unit: array.unit,
        viewed: ofData(arraySourceOf(item, arrays, role, reading)),
        item: null,
        kind: 'data',
      },
    ];
  });
}

// The pixels of maps that the edits leave out of every map (1), as far as
// the page sees them before prep: those without a value in a map, or out
// of the range of the values kept of a map (null: no edits, or a map not
// read yet)
function useLeftOut(
  { kind, draft, arrays }: Resolved,
  keys: string[],
  edits: PrepEdits | null,
): Uint8Array | null {
  const maps =
    kind === 'cube'
      ? []
      : keys.map((key) => arraySourceOf(draft.items[key], arrays[key], 'data', null));
  const values = useSame(useMapsOfFiles(maps));
  return useMemo(() => {
    if (
      edits === null ||
      !hasEdits(edits, keys) ||
      values.length === 0 ||
      values.some((v) => v === undefined)
    )
      return null;
    const out = new Uint8Array(values[0]!.length);
    keys.forEach((key, i) => {
      const [low, high] = keptValues(edits, key);
      values[i]!.forEach((at, p) => {
        if (!Number.isFinite(at) || (low !== null && at < low) || (high !== null && at > high))
          out[p] = 1;
      });
    });
    return out;
    // oxlint-disable-next-line react-hooks/exhaustive-deps -- the keys are those of the values
  }, [edits, values]);
}

// The same array as at the last render while its items are the same (for
// the dependencies of a memo)
function useSame<T>(items: T[]): T[] {
  const last = useRef(items);
  if (items.length !== last.current.length || items.some((item, i) => item !== last.current[i]))
    last.current = items;
  return last.current;
}

// The pixels of an array on the sky, as its map has them
const frameOn = (array: DataArray | undefined) =>
  frameOf(array?.sky?.pixel_scale, array?.sky?.reference_pixel);

// What the view shows without data to look at
function NoData({ resolved }: { resolved: Resolved }) {
  const { kind, slots, draft, arrays } = resolved;
  const chosen = slots.find((slot) => draft.items[slot.key].files.data !== undefined);
  let title = 'No data yet';
  let text = '';
  if (chosen) {
    const of = arrays[chosen.key] ?? NO_ARRAYS;
    const file = draft.items[chosen.key].files.data!.file.split('/').pop();
    const data = of.found.data;
    if (of.errors.data) {
      title = `'${file}' unreadable`;
      text = of.errors.data;
    } else if (data === undefined) {
      title = `Reading ${file}…`;
    } else if (planeToChoose(draft.items[chosen.key].files.data, data)) {
      title = 'Plane not chosen';
      text = `${arrayLabel(data)} has ${imagesOf(data).length} planes`;
    } else {
      const count = kept(data).length;
      title = `'${file}' not ${kind === 'cube' ? 'a cube' : 'a map'}`;
      text = `${count} ${count === 1 ? 'axis' : 'axes'}, needs ${KINDS[kind].ndim}`;
    }
  }
  return <Empty title={title}>{text}</Empty>;
}
