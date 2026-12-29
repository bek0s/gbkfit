// The rotation of the models along their major axis, projected on the line of
// sight (see the server's Rotation), over a cut along that axis.
import type { PVDiagram } from '@/entities/evaluation/views';
import { Dot } from '@/shared/ui/text/Dot';
import styles from './Rotation.module.css';
import type { BoardModel } from '../models';

// What the dots are, beside the title of the cut: a dot of the colour of each
// model, whose name is over its own picture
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

// The dots of a model, those that are on the cut, in its pixels (step: the
// size of one along it, in arcsec, as the positions are)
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
  // Each a line of no length whose round ends are as wide as the dot: round
  // on the page however the cut is stretched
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
