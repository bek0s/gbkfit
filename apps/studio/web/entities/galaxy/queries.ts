// What the library says of a galaxy, and what the server draws of one: its maps,
// its curves, its light in 3d and the extra outputs of the library.
import { useDescribed } from '@/entities/piece/described';
import { arrayIn, type Frame, type Header } from '@/shared/api/client';
import type {
  Draft,
  GalaxyDraft,
  GalaxyExtraRequest,
  GalaxyMap,
  GalaxyMaps,
  GalaxyMapsRequest,
  GalaxyModel,
  GalaxyVolumeRequest,
  GalaxyExtra as SentExtra,
  GalaxyVolume as SentVolume,
} from '@/shared/api/contract';
import { draftQuery } from '@/shared/api/drafts';
import { useLiveQuery } from '@/shared/api/live';
import type { Options } from '@/shared/lib/options';

export const useGalaxyDescription = (galaxy: Draft | null) =>
  useDescribed(draftQuery('/descriptions/galaxy', galaxy));

/** Its problems at the values of its parameters. */
export const useGalaxyValuesDescription = (galaxy: GalaxyDraft | null) =>
  useDescribed(draftQuery('/descriptions/galaxy-values', galaxy));

/** A galaxy by its options, at values of its parameters, to draw. */
export interface GalaxyToDraw extends GalaxyModel {
  content: Options;
  values: Options;
}

/** Its curves along its radius, and the scales of its mass. */
export const useGalaxyCurves = (galaxy: GalaxyModel | null) =>
  useLiveQuery(draftQuery('/renders/galaxy-curves', galaxy));

/** The maps of a galaxy, on a square of `size` by `size` pixels. */
export interface GalaxyPicture extends Omit<GalaxyMaps, keyof Header | 'maps'> {
  maps: (GalaxyMap & { values: Float32Array })[];
}

export const useGalaxyMaps = (asked: GalaxyMapsRequest | null) =>
  useLiveQuery({ ...draftQuery('/renders/galaxy-maps', asked), select: pictureOf }, asked?.view);

const pictureOf = (drawn: Frame<GalaxyMaps>): GalaxyPicture => ({
  ...drawn.header,
  maps: drawn.header.maps.map((map) => ({ ...map, values: arrayIn(drawn, map.array).values })),
});

/** The values of a map, of a component or of all of them (undefined: it has none). */
export const galaxyMapOf = (
  { maps }: GalaxyPicture,
  quantity: GalaxyMap['quantity'],
  component: string | null = null,
): Float32Array | undefined =>
  maps.find((map) => map.quantity === quantity && map.component === component)?.values;

/** The light of a galaxy face-on: its values (z, y, x; z along its axis). */
export interface GalaxyVolume extends SentVolume {
  values: Float32Array;
  shape: number[];
}

export const useGalaxyVolume = (asked: GalaxyVolumeRequest | null) =>
  useLiveQuery({ ...draftQuery('/renders/galaxy-volume', asked), select: volumeOf });

const volumeOf = (drawn: Frame<SentVolume>): GalaxyVolume => ({
  ...drawn.header,
  ...arrayIn(drawn, 'light'),
});

/** An extra output of the library, with its values. */
export interface GalaxyExtra extends SentExtra {
  values: Float32Array;
  shape: number[];
}

export const useGalaxyExtra = (asked: GalaxyExtraRequest | null) =>
  useLiveQuery({ ...draftQuery('/renders/galaxy-extra', asked), select: extraOf });

const extraOf = (drawn: Frame<SentExtra>): GalaxyExtra => ({
  ...drawn.header,
  ...arrayIn(drawn, 'values'),
});
