// What the viewers ask the server for. What they draw takes the values.
import { useMemo } from 'react';
import { MOMENTS, type Moment } from '@/entities/dataset/moments';
import { ofData, useView } from '@/entities/evaluation/queries';
import type { DatasetSource } from '@/shared/api/contract';
import { type Pixel, type Region } from '@/shared/map/pixels';
import type { Layer } from './layers';

// A map as far as it is read: the one before stays while the next comes
interface MapRead {
  values?: Float32Array;
  isPending: boolean;
  error: Error | null;
}

const partOf = ({ item, kind }: Layer) => ({ item, kinds: [kind] });

// The values of a channel of a cube, or of a map, which is of one channel
export function usePlane(layer: Layer, channel: number): MapRead & { range?: [number, number] } {
  const { data, isPending, error } = useView(layer.viewed, {
    view: 'planes',
    ...partOf(layer),
    channel,
  });
  const plane = data?.of[layer.kind];
  return { values: plane?.values, range: plane?.display_range ?? undefined, isPending, error };
}

// The map of a moment of the data (undefined: none is asked for), of the values
// of their dataset as a fit has them, or without one, of the cube as it is
export function useCubeMoment(
  layer: Layer,
  dataset: DatasetSource | null,
  moment: Moment | undefined,
  { snr, line, channels }: { snr: number; line: string | null; channels: [number, number] | null },
): MapRead & {
  // Whether the dataset is its signal alone, which snr then says nothing of
  isSignalAlone: boolean;
} {
  const kind = dataset ? 'data' : layer.kind;
  const method = moment?.method ?? 'moments';
  const { data, isPending, error } = useView(
    moment ? (dataset ? ofData(dataset) : layer.viewed) : null,
    {
      view: 'moments',
      item: dataset ? null : layer.item,
      kinds: [kind],
      // Those measured together, so that going from one to the other is at once
      maps: MOMENTS.filter((each) => each.method === method).map(({ key }) => key),
      seed_snr: snr,
      line,
      // A line has its own
      channels: line === null ? channels : null,
    },
  );
  return {
    values: moment && data?.of[kind]?.get(moment.key),
    isPending,
    error,
    isSignalAlone: dataset !== null && data?.answer.mask === 'data',
  };
}

export interface SpectrumOfCube {
  values: (number | null)[];
  // The coordinates of the channels, and their unit (null: not known)
  spectral: number[] | null;
  unit: string | null;
}

// The spectrum of a pixel, or without one, the sum of those of a selection, or
// of all of them; of errors, the error of that sum
export function useCubeSpectrum(
  layer: Layer,
  pixel: Pixel | null,
  selection: Region | null,
): { spectrum?: SpectrumOfCube; error: Error | null } {
  const { data, error } = useView(layer.viewed, {
    view: 'spectra',
    ...partOf(layer),
    region: regionOf(pixel, selection),
  });
  const values = data?.of[layer.kind]?.values;
  const axis = data?.answer.spectral_axis;
  const spectrum = useMemo(
    () => values && { values, spectral: axis?.values ?? null, unit: axis?.unit ?? null },
    [values, axis],
  );
  return { spectrum, error };
}

function regionOf(pixel: Pixel | null, selection: Region | null) {
  if (pixel) return { kind: 'pixel' as const, x: pixel[0], y: pixel[1] };
  if (!selection) return { kind: 'field' as const };
  const [x0, x1, y0, y1] = selection;
  return { kind: 'box' as const, x0, x1, y0, y1 };
}

// A map of a dataset, as a fit has it, or without a dataset, as it is in its
// file, as the errors and the mask always are. The map of the file stands in for
// that of the dataset until this is read, but not if it cannot be.
export function useMapLayer(
  item: string,
  layer: Layer,
  dataset: DatasetSource | null,
): { values?: Float32Array; unit: string | null; isFitted: boolean; error: Error | null } {
  const ofFile = usePlane(layer, 0);
  const isOfDataset = layer.key === 'data' && dataset !== null;
  const { data, error } = useView(isOfDataset ? ofData(dataset) : null, {
    view: 'planes',
    item,
    kinds: ['data'],
    channel: 0,
  });
  const fitted = data?.of.data;
  if (isOfDataset && error) return { unit: layer.unit, isFitted: false, error };
  const isFitted = isOfDataset && fitted !== undefined;
  return {
    values: isFitted ? fitted.values : ofFile.values,
    unit: isFitted ? fitted.unit : layer.unit,
    isFitted,
    error: ofFile.error,
  };
}
