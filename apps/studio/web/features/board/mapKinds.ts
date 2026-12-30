// The kinds of maps that a board compares, e.g. the velocities. They are the moments of cubes, or
// the items of an observation of maps.
import { coloursOfItem } from '@/entities/dataset/moments';
import { LEAST_LIGHT, whereBright } from '@/entities/evaluation/light';
import type { EvaluatedItem } from '@/shared/api/contract';
import { robustRange } from '@/shared/map/range';
import type { Compared } from './compared';
import { subjectOf, type BoardModel } from './models';

export interface Drawn {
  values: Float32Array;
}

export interface MapKind {
  key: string;
  title: string;
  unit: string;
  // The item of the maps. It gives their size, whether there are data, and in what units the
  // residuals can be shown.
  item: EvaluatedItem;
  maps: Compared<Drawn>;
}

// The range of the colours of the data and the models. Null if it is not known yet.
export function mapRangeOf({ key, maps }: MapKind, models: BoardModel[]) {
  const base = maps.data ?? maps.models[0]?.model;
  if (!base) return null;
  const { placement } = subjectOf(models).evaluated;
  return robustRange(base.values, coloursOfItem(key, placement?.systemic_velocity));
}

// Blanks the maps of a part of a model where the part has next to none of the light of the whole
// model. The velocities there are of a tail that is too faint to matter. The maps of the light stay
// as they are.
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

// The values where the light of a part is enough of that of the whole. They are kept with the
// values, so that a map draws them once.
function whereLit(values: Float32Array, light: Float32Array, whole: Float32Array): Float32Array {
  const kept = lit.get(values);
  if (kept?.whole === whole) return kept.values;
  const blanked = whereBright(values, light, LEAST_LIGHT.ofWhole, whole);
  lit.set(values, { whole, values: blanked });
  return blanked;
}
