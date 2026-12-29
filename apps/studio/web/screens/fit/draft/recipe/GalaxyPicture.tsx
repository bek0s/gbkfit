import type { Item } from '@/entities/fit/recipe/items';
import { mapOf, useGalaxyMaps } from '@/entities/galaxy/queries';
import { isObject, type Options } from '@/entities/library/schema';
import { usePiece } from '@/entities/piece/queries';
import { Thumbnail } from '@/features/viewers/Thumbnail';

// A galaxy of the fit drawn small: the light of its model, at the values of its piece,
// if it has them, as its own screen shows it
export function GalaxyPicture({
  project,
  item,
  options,
  valued,
  size,
  label,
}: {
  project: string;
  item: Item;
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
      values={(galaxy && mapOf(galaxy, 'surface_brightness')) ?? null}
      width={galaxy?.size ?? 0}
      height={galaxy?.size ?? 0}
      size={size}
      label={`The light of the galaxy ${label}`}
    />
  );
}
