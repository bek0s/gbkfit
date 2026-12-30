// The requests of the viewers to the server. The components that draw take the values as props.
import { useMemo } from 'react';
import { MOMENTS, type Moment } from '@/entities/dataset/moments';
import { ofData, useView } from '@/entities/evaluation/queries';
import type { DatasetSource } from '@/shared/api/contract';
import { type Pixel, type Region } from '@/shared/map/pixels';
import type { Layer } from './layers';

// A map from the server. The values of the last request stay until the next ones arrive.
interface MapRead {
  values?: Float32Array;
  isPending: boolean;
  error: Error | null;
}

const partOf = ({ item, kind }: Layer) => ({ item, kinds: [kind] });

// The values of one channel of a cube. A map is a cube of one channel.
export function usePlane(layer: Layer, channel: number): MapRead & { range?: [number, number] } {
  const { data, isPending, error } = useView(layer.viewed, {
    view: 'planes',
    ...partOf(layer),
    channel,
  });
  const plane = data?.of[layer.kind];
  return { values: plane?.values, range: plane?.display_range ?? undefined, isPending, error };
}

// The map of a moment. With a dataset, the moment is that of the values that a fit uses. Without
// one, it is that of the cube in the file. Without a moment, nothing is requested.
export function useCubeMoment(
  layer: Layer,
  dataset: DatasetSource | null,
  moment: Moment | undefined,
  { snr, line, channels }: { snr: number; line: string | null; channels: [number, number] | null },
): MapRead & {
  // Whether the dataset contains only signal, e.g. because it has a mask. The signal-to-noise ratio
  // `snr` is then not used.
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
      // Moments of the same method are requested together, so that the user can change between them
      // without a wait.
      maps: MOMENTS.filter((each) => each.method === method).map(({ key }) => key),
      seed_snr: snr,
      line,
      // The server finds the channels of a line itself.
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
  // The coordinates of the channels, and their unit; null if they are not known
  spectral: number[] | null;
  unit: string | null;
}

// The spectrum of a pixel. Without a pixel, it is the sum over the selection, or over the whole
// cube. For the errors, it is the error of this sum.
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

// A map of a dataset, with the values that a fit uses. Without a dataset, and for the errors and
// the mask, it has the values in the file.
//
// While the map of the dataset is on its way, the map of the file is shown in its place. If the map
// of the dataset cannot be read, the error is returned.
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
