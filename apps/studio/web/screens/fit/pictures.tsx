// The pictures of the pieces of a fit, small, beside their names (in the
// recipe of a fit, and in a comparison): a dataset (what it is, and a map
// of it) and a galaxy (the light of its model).
import { blockPath, useDatasetPicture, useGalaxyRender, usePiece, useProject } from '../../api/queries';
import type { Defs } from '../../components/SchemaForm';
import { Thumbnail } from '../../components/Thumbnail';
import { isObject } from '../galaxy/options';
import { titled } from '../galaxy/schema';
import type { Item, Options } from './recipe';

// What a dataset is, as the library titles its type (e.g. pixel spectra)
export function DatasetKind({ project, dataset, defs }: { project: string; dataset: unknown; defs: Defs | undefined }) {
  const info = useProject(project).data;
  const piece = usePiece(typeof dataset === 'string' ? blockPath(project, info, 'datasets', dataset) : null).data;
  const options = typeof dataset === 'string' ? piece : dataset;
  const type = isObject(options) && typeof options.type === 'string' ? options.type : null;
  return type ? <span className="fx-what">{titled(defs, 'dataset', type).label.toLowerCase()}</span> : null;
}

// A dataset drawn small (see the server's /datasets/picture): of a cube,
// its light; of maps, its velocities, if it has them
export function DatasetPicture({ project, dataset, label }: { project: string; dataset: unknown; label: string }) {
  const picture = useDatasetPicture(project, typeof dataset === 'string' || isObject(dataset) ? (dataset as string | Record<string, unknown>) : null).data;
  return <Thumbnail values={picture?.values ?? null} width={picture?.width ?? 0} height={picture?.height ?? 0} diverging={picture?.kind === 'velocity'} label={`The dataset ${label}`} />;
}

// A galaxy of the fit drawn small: its light, at the values of its piece
// (params/<piece>, if it has them), as its own screen shows it
export function GalaxyPicture({ project, item, options, valued, label }: { project: string; item: Item; options: Options | null; valued: Set<string>; label: string }) {
  const info = useProject(project).data;
  const values = usePiece(item.piece !== null && valued.has(item.piece) ? blockPath(project, info, 'params', item.piece) : null).data;
  const properties = isObject(values) && isObject(values.properties) ? values.properties : {};
  const render = useGalaxyRender(project, options ?? undefined, properties, 'sky', 48).data;
  return <Thumbnail values={render?.maps.light ?? null} width={render?.size ?? 0} height={render?.size ?? 0} label={`The light of the galaxy ${label}`} />;
}
