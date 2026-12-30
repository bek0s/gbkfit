import type { Sampling } from '@/shared/api/contract';

// The largest distance (arcsec), along one of the axes, from the point where the model measures
// positions to the edge of the fields of some observations. null if no field is known.
export function reachOf(observations: Sampling[]): number | null {
  const reaches = observations.flatMap(({ field }) =>
    field === null
      ? []
      : [Math.max(field.width, field.height) / 2 + Math.max(...field.centre.map(Math.abs))],
  );
  return reaches.length > 0 ? Math.max(...reaches) : null;
}
