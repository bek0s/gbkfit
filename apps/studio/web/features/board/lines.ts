// The lines of the models of a board in a plot
import type { Value } from '@/shared/lib/series';
import type { ProfileLine } from '@/shared/plot/ProfilePlot';
import type { BoardModel } from './models';

// `values` gives the values of the model at an index
export function modelLines(
  models: BoardModel[],
  values: (model: number) => readonly Value[],
): ProfileLine[] {
  return models.map(({ key, name, colour, part }, m) => ({
    key,
    name: models.length > 1 ? name : name.toLowerCase(),
    colour,
    part,
    values: values(m),
  }));
}
