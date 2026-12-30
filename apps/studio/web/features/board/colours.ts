// The stretches of the colours of a view: one for the data and the models, and one for the
// residuals. They are kept under a key, e.g. that of a moment.
import { useStretch, type Stretching } from '@/shared/map/stretch';

export interface BoardColours {
  values: Stretching;
  residual: Stretching;
}

export function useBoardColours(key: string): BoardColours {
  return { values: useStretch(`${key}/values`), residual: useStretch(`${key}/residual`) };
}
