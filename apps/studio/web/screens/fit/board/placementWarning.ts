import type { Evaluated } from '@/entities/evaluation/queries';
import { readable } from '@/shared/lib/format';

// Why the model of an observation is nearly empty: the galaxy is out of the field or out of the
// channels. Null if it is in both.
export function placementWarning({ placement, spectral_axis: axis }: Evaluated): string | null {
  if (placement?.is_in_field === false) return 'The centre of the galaxy is out of the field';
  const vsys = placement?.systemic_velocity ?? null;
  if (placement?.is_in_channels !== false || vsys === null || !axis) return null;
  const ends = [Math.min(...axis.values), Math.max(...axis.values)];
  const range = `${ends.map((end) => readable(end, 4)).join(' to ')} km/s`;
  return `The systemic velocity, ${readable(vsys, 4)} km/s, is out of the channels (${range})`;
}
