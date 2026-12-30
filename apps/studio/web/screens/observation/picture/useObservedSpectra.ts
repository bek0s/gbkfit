import { useMemo } from 'react';
import { useView, type Evaluated } from '@/entities/evaluation/queries';
import { drawnKindOf } from '@/entities/observation/kinds';
import type { EvaluatedItem } from '@/shared/api/contract';

// The spectra along a slit, or the spectra of regions
export interface Spectra {
  // A row for each channel, with a value for each spectrum
  values: Float32Array;
  // The velocities of the channels (km/s)
  velocities: number[];
  unit: string;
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
  const hasNoise = isNoisy && item?.kinds.includes('mock') === true;
  const values = useValues(observed, item, hasNoise ? 'mock' : 'model');
  const velocities = observed?.spectral_axis?.values;
  return useMemo(
    () =>
      item && velocities && values ? { values, velocities, unit: item.unit ?? '' } : undefined,
    [item, velocities, values],
  );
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
