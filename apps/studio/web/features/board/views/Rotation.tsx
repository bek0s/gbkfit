// The rotation of the models along their major axis, projected on the line of sight (see Rotation
// of the server). It is drawn over a cut along that axis.
import type { PVDiagram } from '@/entities/evaluation/views';
import { Dot } from '@/shared/ui/text/Dot';
import styles from './Rotation.module.css';
import type { BoardModel } from '../models';

// The key of the rotation, beside the title of the cut. It has a dot in the colour of each model.
// The names of the models are over their own pictures.
export function RotationKey({ models }: { models: BoardModel[] }) {
  return (
    <span
      className={styles.key}
      title="The rotation of the model along its major axis, projected on the line of sight"
    >
      {models.map(({ key, name, colour }) => (
        <Dot
          key={key}
          colour={colour}
          title={models.length > 1 ? `Rotation of ${name}` : undefined}
        />
      ))}
      rotation
    </span>
  );
}

// The dots of the rotation of a model, where they are on the cut. `step` is the size of a pixel
// along the cut in arcsec, the unit of the positions of the rotation.
export function RotationDots({
  pv: { positions, spectral },
  rotation,
  step,
  colour,
}: {
  pv: PVDiagram;
  rotation: { positions: number[]; velocities: number[] };
  step: number;
  colour: string;
}) {
  const [columns, channels] = [positions.length, spectral.length];
  if (columns < 2 || channels < 2) return null;
  const columnOf = (arcsec: number) =>
    (arcsec / step - positions[0]) / (positions[1] - positions[0]);
  const channelOf = (velocity: number) => (velocity - spectral[0]) / (spectral[1] - spectral[0]);
  // Each dot is a line of no length with round ends. Its ends stay round on the page however the
  // cut is stretched.
  const d = rotation.positions
    .map((position, i) => [columnOf(position), channelOf(rotation.velocities[i])] as const)
    .filter(([x, y]) => x >= 0 && x <= columns - 1 && y >= 0 && y <= channels - 1)
    .map(([x, y]) => `M${(x + 0.5).toFixed(2)} ${(channels - y - 0.5).toFixed(2)}h0`)
    .join('');
  return (
    <g className={styles.dots}>
      <path className={styles.halo} d={d} />
      <path d={d} style={{ stroke: colour }} />
    </g>
  );
}
