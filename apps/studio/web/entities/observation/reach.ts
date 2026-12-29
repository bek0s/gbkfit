import type { Sampling } from '@/shared/api/contract';

// How far the fields of observations reach from where the model measures positions, along
// either axis of the sky or of their pixels (arcsec); null: none has one that is known
export function reachOf(observations: Sampling[]): number | null {
  const reaches = observations.flatMap(({ field }) =>
    field === null
      ? []
      : [Math.max(field.width, field.height) / 2 + Math.max(...field.centre.map(Math.abs))],
  );
  return reaches.length > 0 ? Math.max(...reaches) : null;
}
