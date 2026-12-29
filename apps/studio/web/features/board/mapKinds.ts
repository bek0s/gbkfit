// The kinds of maps that a board compares, e.g. the velocities: moments of
// cubes, or the items of an observation of maps.
import type { EvaluatedItem } from '@/shared/api/contract';
import { robustRange, type Colours } from '@/shared/map/range';
import type { Compared } from './compared';
import { subjectOf, type BoardModel } from './models';

export interface Drawn {
  values: Float32Array;
}

export interface MapKind {
  key: string;
  title: string;
  unit: string;
  // Whether it is of velocities, whose colours diverge about the systemic one
  isVelocity: boolean;
  // What the maps are of: their size, whether there are data, and how their
  // residuals can be shown
  item: EvaluatedItem;
  maps: Compared<Drawn>;
}

// The range of the colours of the data and the models (null: not known yet)
export function rangeOf({ maps, isVelocity }: MapKind, models: BoardModel[]) {
  const base = maps.data ?? maps.models[0]?.model;
  if (!base) return null;
  const middle = isVelocity ? middleOf(base.values, subjectOf(models)) : 'sequential';
  return robustRange(base.values, middle);
}

// The middle of the colours of velocities: the systemic velocity of a model,
// or, if they are not about it (e.g. at starts far from the data), their median
function middleOf(velocities: Float32Array, model: BoardModel): Colours {
  const vsys = model.evaluated.placement?.systemic_velocity ?? null;
  const [low, high] = robustRange(velocities, 'sequential');
  const width = high - low;
  return vsys !== null && vsys > low - width && vsys < high + width ? vsys : 'median';
}

// The least share of the light of a model, in a pixel, of a part of it alone
// whose other values are shown there
const LEAST_SHARE = 0.01;

// The kinds with the maps of a part of a model alone, but that of its light,
// blank where it has next to none of the light: its velocities there are of a
// tail too faint to matter
export function partsWhereLit(models: BoardModel[], kinds: MapKind[]): MapKind[] {
  const lights = kinds.find(({ key }) => key === 'moment0')?.maps.models;
  const whole = lights?.[0].model;
  if (!lights || !whole || !models.some(({ part }) => part)) return kinds;
  return kinds.map((kind) => {
    if (kind.key === 'moment0') return kind;
    const shown = kind.maps.models.map((maps, m) => {
      const own = lights[m].model;
      return models[m].part && maps.model && own
        ? { model: { values: whereLit(maps.model.values, own.values, whole.values) } }
        : maps;
    });
    return { ...kind, maps: { ...kind.maps, models: shown } };
  });
}

const lit = new WeakMap<Float32Array, { whole: Float32Array; values: Float32Array }>();

// Values where a light is enough of a whole (NaN elsewhere), kept with them, so
// that their map is drawn once
function whereLit(values: Float32Array, light: Float32Array, whole: Float32Array): Float32Array {
  const kept = lit.get(values);
  if (kept?.whole === whole) return kept.values;
  const blanked = values.map((v, i) => (light[i] >= LEAST_SHARE * whole[i] ? v : NaN));
  lit.set(values, { whole, values: blanked });
  return blanked;
}
