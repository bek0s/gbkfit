// What the viewers ask the server for. What they draw takes the values.
import type { Moment } from '@/entities/dataset/moments';
import type { Reading } from '@/shared/api/contract';
import {
  useChannel,
  useDatasetMap,
  useDatasetMoments,
  useMap,
  useMoments,
  useSpectrum,
  type DatasetOf,
} from '@/shared/api/queries';
import { type Pixel, type Region } from '@/shared/map/pixels';
import type { Layer } from './layers';

// A map as far as it is read: the one before stays while the next comes
interface MapRead {
  values?: Float32Array;
  isPending: boolean;
  error: Error | null;
}

interface CubeRead {
  layer: Layer;
  // How the spectral axis is read
  reading: Reading | null;
}

export function useCubeChannel(
  { layer, reading }: CubeRead,
  channel: number,
): MapRead & { range?: [number, number] } {
  const { data, isPending, error } = useChannel(layer.path, layer.hdu, channel, reading);
  return { values: data?.values, range: data?.range, isPending, error };
}

// The map of a moment of the data (undefined: none is asked for), of the values
// of their dataset as a fit has them, or without one, of the cube as it is in
// its file
export function useCubeMoment(
  { layer, reading }: CubeRead,
  dataset: DatasetOf | null,
  moment: Moment | undefined,
  { snr, line, channels }: { snr: number; line: string | null; channels: [number, number] | null },
): MapRead & {
  // Whether the dataset is its signal alone, which snr then says nothing of
  isSignalAlone: boolean;
} {
  const isAsked = moment !== undefined;
  const method = moment?.method ?? 'moments';
  const ofFile = useMoments(
    layer.path,
    layer.hdu,
    snr,
    isAsked && dataset === null,
    method,
    reading,
    line,
    channels,
  );
  const ofDataset = useDatasetMoments(isAsked ? dataset : null, snr, method, channels);
  const { isPending, error } = dataset ? ofDataset : ofFile;
  const maps = dataset ? ofDataset.data?.maps : ofFile.data;
  return {
    values: moment && maps?.get(moment.key),
    isPending,
    error,
    isSignalAlone: dataset !== null && ofDataset.data?.isSignalAlone === true,
  };
}

export interface CubeSpectrum {
  values: (number | null)[];
  // The coordinates of the channels, and their unit (null: not known)
  spectral: number[] | null;
  unit: string | null;
}

// The spectrum of a pixel, or without one, the sum of those of a selection, or
// of all of them
export function useCubeSpectrum(
  { layer, reading }: CubeRead,
  pixel: Pixel | null,
  selection: Region | null,
): { spectrum?: CubeSpectrum; error: Error | null } {
  const { data, error } = useSpectrum(
    layer.path,
    layer.hdu,
    pixel,
    selection,
    reading,
    true,
    layer.errors ?? null,
  );
  return { spectrum: data, error };
}

// A map of a dataset, as a fit has it, or without a dataset, as it is in its
// file, as the errors and the mask always are
export function useMapLayer(
  item: string,
  layer: Layer,
  dataset: DatasetOf | null,
): { values?: Float32Array; unit: string | null; isFitted: boolean; error: Error | null } {
  const ofFile = useMap(layer);
  const ofDataset = useDatasetMap(layer.key === 'data' ? dataset : null, item).data;
  const isFitted = layer.key === 'data' && dataset !== null && ofDataset !== undefined;
  return {
    values: isFitted ? ofDataset.values : ofFile.data?.values,
    unit: isFitted ? ofDataset.unit : layer.unit,
    isFitted,
    error: ofFile.error,
  };
}
