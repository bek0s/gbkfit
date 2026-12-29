// A dataset of a project drawn small: of a cube, its light; of maps, its
// velocities, if it has them.
import { useDatasetPicture } from '@/entities/dataset/queries';
import { Thumbnail } from './Thumbnail';

// The most pixels across it
const PIXELS = 48;

export function DatasetThumbnail({
  project,
  dataset,
  label,
  size,
}: {
  project: string;
  dataset: string | Record<string, unknown> | null;
  label: string;
  size?: number;
}) {
  const picture = useDatasetPicture(
    dataset === null ? null : { project, dataset, size: PIXELS },
  ).data;
  const [height, width] = picture?.shape ?? [0, 0];
  return (
    <Thumbnail
      values={picture?.values ?? null}
      width={width}
      height={height}
      diverging={picture?.quantity === 'velocity'}
      ratio={picture?.pixel_ratio}
      size={size}
      label={`The dataset ${label}`}
    />
  );
}
