// The kinds of maps that a board compares, e.g. the velocities: moments of
// cubes, or the items of an observation of maps.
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
  // What the maps are of: their size, whether there are data, and how their
  // residuals can be shown
  item: EvaluatedItem;
  maps: Compared<Drawn>;
}

// The range of the colours of the data and the models (null: not known yet)
export function mapRangeOf({ key, maps }: MapKind, models: BoardModel[]) {
  const base = maps.data ?? maps.models[0]?.model;
  if (!base) return null;
  const { placement } = subjectOf(models).evaluated;
  return robustRange(base.values, coloursOfItem(key, placement?.systemic_velocity));
}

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

// Values where a light is enough of a whole, kept with them, so that their map is
// drawn once
function whereLit(values: Float32Array, light: Float32Array, whole: Float32Array): Float32Array {
  const kept = lit.get(values);
  if (kept?.whole === whole) return kept.values;
  const blanked = whereBright(values, light, LEAST_LIGHT.ofWhole, whole);
  lit.set(values, { whole, values: blanked });
  return blanked;
}
