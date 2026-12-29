// A dataset of a project drawn small (see useDatasetPicture): of a cube, its
// light; of maps, its velocities, if it has them.
import { useDatasetPicture } from '@/entities/dataset/queries';
import { Thumbnail } from './Thumbnail';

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
  const picture = useDatasetPicture(project, dataset).data;
  return (
    <Thumbnail
      values={picture?.values ?? null}
      width={picture?.width ?? 0}
      height={picture?.height ?? 0}
      diverging={picture?.kind === 'velocity'}
      ratio={picture?.pixel_ratio}
      size={size}
      label={`The dataset ${label}`}
    />
  );
}
