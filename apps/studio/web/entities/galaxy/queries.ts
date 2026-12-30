// The library's description of a galaxy, and what the server draws of it: its maps, its curves, its
// light in 3D and in slices, and the extra outputs of the library.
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
  GalaxySlicesRequest,
  GalaxyVolumeRequest,
  GalaxyExtra as SentExtra,
  GalaxySlices as SentSlices,
  GalaxyVolume as SentVolume,
} from '@/shared/api/contract';
import { draftQuery } from '@/shared/api/drafts';
import { useLiveQuery } from '@/shared/api/live';
import type { Options } from '@/shared/lib/options';

export const useGalaxyDescription = (galaxy: Draft | null) =>
  useDescribed(draftQuery('/descriptions/galaxy', galaxy));

/** The problems of a galaxy at the values of its parameters. */
export const useGalaxyValuesDescription = (galaxy: GalaxyDraft | null) =>
  useDescribed(draftQuery('/descriptions/galaxy-values', galaxy));

/** The options of a galaxy and the values of its parameters, for a drawing. */
export interface GalaxyToDraw extends GalaxyModel {
  content: Options;
  values: Options;
}

/** The curves of a galaxy along its radius, and the scales of its mass. */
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

/**
 * The values of a map of one component, or of all components together; undefined if there is no
 * such map.
 */
export const galaxyMapOf = (
  { maps }: GalaxyPicture,
  quantity: GalaxyMap['quantity'],
  component: string | null = null,
): Float32Array | undefined =>
  maps.find((map) => map.quantity === quantity && map.component === component)?.values;

/**
 * The light of a galaxy seen face-on, as a cube with the axes z, y, x, where z is the axis of the
 * galaxy.
 */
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

/** Slices through the light of a galaxy, parallel to its plane, from the plane upwards. */
export interface GalaxySlices extends Omit<SentSlices, keyof Header | 'heights'> {
  /** The height of each slice above the plane, in arcsec, and its light. */
  slices: { height: number; values: Float32Array }[];
  /** The number of pixels of a slice along y and along x. */
  shape: [number, number];
}

export const useGalaxySlices = (asked: GalaxySlicesRequest | null) =>
  useLiveQuery({ ...draftQuery('/renders/galaxy-slices', asked), select: slicesOf });

const slicesOf = (drawn: Frame<SentSlices>): GalaxySlices => {
  const { heights, pixel_scale, centre } = drawn.header;
  const { values, shape } = arrayIn(drawn, 'slices');
  const [, ny, nx] = shape;
  return {
    pixel_scale,
    centre,
    shape: [ny, nx],
    slices: heights.map((height, i) => ({
      height,
      values: values.subarray(i * ny * nx, (i + 1) * ny * nx),
    })),
  };
};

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
