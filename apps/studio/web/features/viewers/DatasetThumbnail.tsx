// A dataset of a project drawn small: of a cube, its light; of maps, its
// velocities, if it has them; nothing of a type that has no picture.
import { useDatasetPicture } from '@/entities/dataset/queries';
import { useLibrary } from '@/entities/library/queries';
import { useProject } from '@/entities/project/queries';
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
  const types = useLibrary().data?.dataset_types;
  const { data: info } = useProject(project);
  const type =
    typeof dataset === 'string' ? info?.pieceOf('datasets', dataset)?.type : dataset?.type;
  const isPictured = typeof type === 'string' && types?.[type]?.has_picture;
  const picture = useDatasetPicture(
    dataset !== null && isPictured ? { project, dataset, size: PIXELS } : null,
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
