// The residuals of a board: the data minus a model.
import { significant } from '@/shared/lib/format';
import type { ItemArrays, ObservedArray } from './models';

// Over the noise (in σ), or in the unit of the data
export type ResidualMode = 'sigma' | 'difference';

// Over the noise, the colours span this many σ about 0
const SIGMAS = 5;

// How the residuals of an item are shown: over the noise only if they can be
export function modeOf(item: ItemArrays, mode: ResidualMode): ResidualMode {
  return item.residual ? mode : 'difference';
}

// The residuals of an item shown so (none without data)
export function residualOf(item: ItemArrays, mode: ResidualMode): ObservedArray | undefined {
  return mode === 'sigma' ? item.residual : item.difference;
}

// The range of their colours: over the noise, one for all; in the unit of the
// data, half the range of the colours of the data, about 0 (null: not known)
export function residualRange(
  mode: ResidualMode,
  data: [number, number] | null,
): [number, number] | null {
  if (mode === 'sigma') return [-SIGMAS, SIGMAS];
  if (data === null) return null;
  const half = (data[1] - data[0]) / 2 || 1;
  return [-half, half];
}

// Their rms, as their title says it, e.g. 'rms 4.9σ' (none of no values)
export function rmsText(values: Float32Array | undefined, mode: ResidualMode): string | undefined {
  let sum = 0;
  let count = 0;
  for (const v of values ?? []) {
    if (!Number.isFinite(v)) continue;
    sum += v * v;
    count++;
  }
  return count
    ? `rms ${significant(Math.sqrt(sum / count), 2)}${mode === 'sigma' ? 'σ' : ''}`
    : undefined;
}

const differences = new WeakMap<Float32Array, WeakMap<Float32Array, Float32Array>>();

// The data minus a model, of maps of one size (none of others), kept with
// them: the same array as long as they are, so that its map is drawn once
export function differenceOf(data: Float32Array, model: Float32Array): Float32Array | undefined {
  if (data.length !== model.length) return undefined;
  const kept = differences.get(data) ?? new WeakMap<Float32Array, Float32Array>();
  differences.set(data, kept);
  if (!kept.has(model))
    kept.set(
      model,
      data.map((v, i) => v - model[i]),
    );
  return kept.get(model);
}
