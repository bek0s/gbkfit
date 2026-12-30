// The part of a galaxy that is drawn finely when the user has zoomed in
import type { GalaxyLight } from '@/entities/galaxy/lightIn3d';
import type { LightBox, Vector } from '@/shared/api/contract';

/**
 * How much of a finer grid, on each side, blends into the grid around it. The two show the same
 * light with different sharpness, so a sudden change between them would show as a line.
 */
export const BLEND = 0.06;

/**
 * What the view shows, whichever way it is turned: a sphere. Lengths are in widths of the field of
 * the maps. The axes are those of the scene: the plane of the galaxy, and the axis towards us.
 */
export interface CloseUp {
  centre: Vector;
  radius: number;
}

/**
 * The part of the galaxy that is drawn finely; null for the field of the maps. A part has a margin
 * around the view, where it blends into the coarser light around it.
 */
export function partOf(
  { centre, radius }: CloseUp,
  { face_on, field_width }: Pick<GalaxyLight, 'face_on' | 'field_width'>,
): LightBox | null {
  const half = radius / (1 - 2 * BLEND);
  if (half >= 0.5) return null;
  const [x, y, z] = centre;
  // The inverse of a rotation is its transpose
  const onSky = [0, 1, 2].map(
    (i) => field_width * (face_on[0][i] * x + face_on[1][i] * y - face_on[2][i] * z),
  );
  const moved = (by: number) => onSky.map((at) => at + by * field_width) as Vector;
  return { low: moved(-half), high: moved(half) };
}
