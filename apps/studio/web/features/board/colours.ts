// The stretches of the colours of a view: of its data and models, and of
// its residuals, each kept for a key (e.g. a moment).
import { useStretch, type Stretching } from '@/shared/map/stretch';

export interface BoardColours {
  values: Stretching;
  residual: Stretching;
}

export function useBoardColours(key: string): BoardColours {
  return { values: useStretch(`${key}/values`), residual: useStretch(`${key}/residual`) };
}
