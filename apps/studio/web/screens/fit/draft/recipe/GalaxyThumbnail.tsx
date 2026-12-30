import type { RecipeItem } from '@/entities/fit/recipe/items';
import { galaxyMapOf, useGalaxyMaps } from '@/entities/galaxy/queries';
import { usePiece } from '@/entities/piece/queries';
import { Thumbnail } from '@/features/viewers/Thumbnail';
import { isObject, type Options } from '@/shared/lib/options';

// A small picture of a galaxy of the fit: the light of its model, as its own screen shows it. It
// uses the saved values of its piece, if there are any.
export function GalaxyThumbnail({
  project,
  item,
  options,
  valued,
  size,
  label,
}: {
  project: string;
  item: RecipeItem;
  options: Options | null;
  valued: Set<string>;
  size?: number;
  label: string;
}) {
  const hasValues = item.piece !== null && valued.has(item.piece);
  const values = usePiece(project, 'params', hasValues ? item.piece : null).data?.content;
  const properties = isObject(values?.properties) ? values.properties : {};
  const galaxy = useGalaxyMaps(
    options && { project, content: options, values: properties, view: 'sky', size: 48 },
  ).data;
  return (
    <Thumbnail
      values={(galaxy && galaxyMapOf(galaxy, 'surface_brightness')) ?? null}
      width={galaxy?.size ?? 0}
      height={galaxy?.size ?? 0}
      size={size}
      label={`The light of the galaxy ${label}`}
    />
  );
}
