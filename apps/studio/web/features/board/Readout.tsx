// The data and the models at the point of a view that the pointer is over, in
// the bar at the foot of the page: where it is, the data (± their error), and
// each model with its residual, but of a part alone, whose residual says
// nothing: in σ, if they are shown so, and of one model also in the unit of
// the data.
import { short } from '@/shared/lib/format';
import { isKnown, type Value } from '@/shared/lib/series';
import { InPlace } from '@/shared/ui/slots';
import type { Compared } from './compared';
import type { BoardModel } from './models';
import type { ResidualMode } from './residuals';

export function Readout<T>({
  place,
  models,
  compared,
  at,
  mode = 'difference',
  unit,
}: {
  place: string[];
  models: BoardModel[];
  compared: Compared<T>;
  // The value at the point
  at: (one: T) => Value;
  mode?: ResidualMode;
  unit: string;
}) {
  const valueOf = (one: T | undefined): Value => (one === undefined ? undefined : at(one));
  const [data, error] = [valueOf(compared.data), valueOf(compared.error)];
  const several = models.filter(({ part }) => !part).length > 1;
  const dataText = isKnown(data)
    ? `data ${short(data)}${isKnown(error) ? ` ± ${short(error)}` : ''}`
    : 'no data';
  const modelText = (model: BoardModel, m: number): string => {
    const name = several ? model.name : model.name.toLowerCase();
    const value = valueOf(compared.models[m]?.model);
    if (!isKnown(value)) return `${name} none`;
    if (model.part || !isKnown(data)) return `${name} ${short(value)}`;
    const sigma = mode === 'sigma' ? valueOf(compared.models[m]?.residual) : undefined;
    const left = short(data - value);
    const over = isKnown(sigma) ? `${short(sigma)}σ` : null;
    return several
      ? `${name} ${short(value)} (residual ${over ?? left})`
      : `${name} ${short(value)} · residual ${left}${over ? ` (${over})` : ''}`;
  };
  return (
    <InPlace name="readout">
      {[...place, compared.data !== undefined && dataText, ...models.map(modelText), unit]
        .filter(Boolean)
        .join(' · ')}
    </InPlace>
  );
}
