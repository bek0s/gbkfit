import { useMemo } from 'react';
import { MOMENTS_SNR } from '@/entities/dataset/moments';
import { useView, type Evaluated } from '@/entities/evaluation/queries';
import { drawnKindOf } from '@/entities/observation/kinds';
import { noiseOfRegions } from '@/entities/observation/regions';
import type { EvaluatedItem } from '@/shared/api/contract';

// The spectra along a slit, or the spectra of regions
export interface Spectra {
  // A row for each channel, with a value for each spectrum
  values: Float32Array;
  // The velocities of the channels (km/s)
  velocities: number[];
  unit: string;
  // For each spectrum, the smallest value that counts as signal; null if there is no noise
  floors: Float32Array | null;
}

export function useObservedSpectra(
  observed: Evaluated | undefined,
  isNoisy: boolean,
): Spectra | undefined {
  const drawnKind = drawnKindOf(observed?.observation_type);
  const item =
    drawnKind?.measures === 'spectra' && drawnKind.at !== 'pixels'
      ? itemOf(observed, 'spectra')
      : undefined;
  const model = useValues(observed, item, 'model');
  const mock = useValues(observed, isNoisy ? item : undefined, 'mock');
  const hasNoise = isNoisy && item?.kinds.includes('mock') === true;
  const velocities = observed?.spectral_axis?.values;
  return useMemo(() => {
    if (!item || !velocities || !model) return undefined;
    const seen = { velocities, unit: item.unit ?? '' };
    if (!hasNoise) return { ...seen, values: model, floors: null };
    if (!mock) return undefined;
    const noise = noiseOfRegions(mock, model, item.shape.at(-1)!);
    return { ...seen, values: mock, floors: noise.map((each) => MOMENTS_SNR * each) };
  }, [item, velocities, model, mock, hasNoise]);
}

export const itemOf = (observed: Evaluated | undefined, name: string) =>
  observed?.items.find((item) => item.name === name);

// The values of an item of an evaluation, with noise (`mock`) or without. They are undefined if
// there is no item, or until they are read.
export function useValues(
  observed: Evaluated | undefined,
  item: EvaluatedItem | undefined,
  kind: 'model' | 'mock',
): Float32Array | undefined {
  const { data, isPlaceholderData } = useView((item && observed) ?? null, {
    view: 'planes',
    item: item?.name ?? null,
    kinds: ['model', 'mock'],
    channel: 0,
  });
  return isPlaceholderData ? undefined : data?.of[kind]?.values;
}

// One of the spectra, by its index
export function spectrumAt({ values, velocities }: Spectra, place: number): (number | null)[] {
  const n = values.length / velocities.length;
  return velocities.map((_, channel) => {
    const value = values[channel * n + place];
    return Number.isFinite(value) ? value : null;
  });
}
