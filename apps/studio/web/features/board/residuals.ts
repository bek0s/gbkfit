// The residuals of a board: the data minus a model
import { significant } from '@/shared/lib/format';
import type { EvaluatedItem } from '@/shared/api/contract';

// In σ, or in the unit of the data
export type ResidualMode = 'sigma' | 'difference';

// In σ, the colours go from -SIGMAS to SIGMAS
const SIGMAS = 5;

// How the residuals of an item are shown. They are in σ only if the item has such residuals.
export function modeOf(item: EvaluatedItem, mode: ResidualMode): ResidualMode {
  return item.kinds.includes('wresidual') ? mode : 'difference';
}

// The kind of array of the residuals in each mode
export const RESIDUAL = { sigma: 'wresidual', difference: 'residual' } as const;

export const hasResidual = ({ kinds }: EvaluatedItem, mode: ResidualMode): boolean =>
  kinds.includes(RESIDUAL[mode]);

// The range of the colours of the residuals. In σ it is the same for all. In the unit of the data
// it is centred on 0 and as wide as that of the data. Null if that of the data is not known.
export function residualRange(
  mode: ResidualMode,
  data: [number, number] | null,
): [number, number] | null {
  if (mode === 'sigma') return [-SIGMAS, SIGMAS];
  if (data === null) return null;
  const half = (data[1] - data[0]) / 2 || 1;
  return [-half, half];
}

// The rms of residuals as their title says it, e.g. 'rms 4.9σ'. Undefined if there are no values.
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

// The data minus a model. Undefined if the two maps are not of the same size. The difference is
// kept with them, so that a map draws it once.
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
