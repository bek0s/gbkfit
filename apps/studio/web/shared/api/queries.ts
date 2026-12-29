// What the page reads from the server and changes on it, with the keys of
// its cache (which the events of the server refresh, see
// app/stream.ts).
import { keepPreviousData, useQueries, useQuery, useQueryClient } from '@tanstack/react-query';
import { createContext, useContext } from 'react';
import { call } from './client';
import type { DataArray, GalaxyRenderInfo } from './contract';

export const keys = {
  view: (...parts: (string | number)[]) => ['view', ...parts],
};

// Queries side by side: each that asks nothing (e.g. of no path) has a key
// of its own, for they would all have the same
export function keyed<Q extends { queryKey: readonly unknown[]; enabled?: boolean }>(
  queries: Q[],
): Q[] {
  return queries.map((query, i) =>
    query.enabled === false ? { ...query, queryKey: ['none', i] } : query,
  );
}

// What the values of errors are
export type ErrorKind = NonNullable<DataArray['error_kind']>;

// The curves of a galaxy (by its index: the first) of each of runs at its
// best fit, and their bands of its posterior, if it has one (see the
// server's /views/run-curves), in their order
export function useRunCurves(runs: string[], galaxy = 0) {
  return useQueries({ queries: runs.map((run) => runCurvesQuery(run, galaxy)) });
}

// The same of each of a number of galaxies of a run
export function useCurvesOfGalaxies(run: string, count: number) {
  return useQueries({
    queries: Array.from({ length: count }, (_, galaxy) => runCurvesQuery(run, galaxy)),
  });
}

function runCurvesQuery(run: string, galaxy: number) {
  return {
    queryKey: keys.view('run-curves', run, galaxy),
    retry: false,
    staleTime: Infinity,
    queryFn: ({ signal }: { signal: AbortSignal }) =>
      call('post', '/views/run-curves', { signal, body: { run, galaxy, samples: 100 } }),
  };
}

// The curves of a galaxy (by its index) of a setup of the given options at
// the starts of its parameters (see the server's /views/setup-curves); as
// the setup changes, those before it until they are known
export function useSetupCurves(
  path: string,
  setup: Record<string, unknown> | undefined,
  galaxy: number,
) {
  return useQuery({
    queryKey: keys.view('setup-curves', path, JSON.stringify(setup ?? null), galaxy),
    enabled: setup !== undefined,
    retry: false,
    placeholderData: keepPreviousData,
    queryFn: ({ signal }) =>
      call('post', '/views/setup-curves', { signal, body: { path, setup: setup ?? {}, galaxy } }),
  });
}

// A lens of the options of a piece, as the library describes it: its
// parameters, by the names of the lens, and its problems (see the
// server's LensInfo)
// (with the options it describes, as the description of earlier options
// stays while that of the next comes)
export function useLensDescription(project: string, lens: Record<string, unknown> | undefined) {
  return useQuery({
    queryKey: keys.view('lens-describe', project, JSON.stringify(lens ?? null)),
    enabled: lens !== undefined,
    placeholderData: keepPreviousData,
    retry: false,
    queryFn: async ({ signal }) => ({
      ...(await call('post', '/lenses/describe', { signal, body: { project, lens: lens ?? {} } })),
      of: lens ?? {},
    }),
  });
}

// The problems of how the files of a dataset of options (its files
// relative to the project) fit together, from their headers alone (e.g.
// errors of another shape than their data), each at the path of its
// option (see the server's check_dataset)
export function useDatasetCheck(project: string, dataset: Record<string, unknown> | undefined) {
  return useQuery({
    queryKey: keys.view('dataset-check', project, JSON.stringify(dataset ?? null)),
    enabled: dataset !== undefined,
    placeholderData: keepPreviousData,
    retry: false,
    queryFn: ({ signal }) =>
      call('post', '/datasets/check', { signal, body: { project, dataset: dataset ?? {} } }),
  });
}

// The problems of the values of a dataset of options, which are read
// (e.g. a cube with a continuum; see the server's check_dataset_values)
export function useDatasetValuesCheck(
  project: string,
  dataset: Record<string, unknown> | undefined,
) {
  return useQuery({
    queryKey: keys.view('dataset-values', project, JSON.stringify(dataset ?? null)),
    enabled: dataset !== undefined,
    retry: false,
    queryFn: ({ signal }) =>
      call('post', '/datasets/check-values', { signal, body: { project, dataset: dataset ?? {} } }),
  });
}

// The field of a view of a lens: its half-width and its centre (x, y;
// arcsec)
export type LensFrame = { half: number; centre: [number, number] };

// What a lens makes of a source behind it, at the properties of its
// parameters, without its pieces hidden (by index): its deflection over a
// field (null: one the server fits to the lens), its critical curves and
// its caustics (see the server's LensViewInfo)
export function useLensView(
  project: string,
  lens: Record<string, unknown> | undefined,
  properties: Record<string, unknown>,
  frame: LensFrame | null,
  hidden: number[],
  size = 96,
) {
  const client = useQueryClient();
  const key = (of: LensFrame | null) =>
    keys.view(
      'lens',
      project,
      JSON.stringify(lens ?? null),
      JSON.stringify(properties),
      size,
      JSON.stringify(of),
      hidden.join(','),
    );
  // (no placeholder: the screen draws the last view while the next comes)
  return useQuery({
    queryKey: key(frame),
    enabled: lens !== undefined,
    retry: false,
    queryFn: async ({ signal }) => {
      const view = await call('post', '/views/lens', {
        signal,
        body: {
          project,
          lens: lens ?? {},
          properties,
          size,
          half: frame?.half ?? null,
          centre: frame?.centre ?? null,
          hidden,
        },
      });
      // (a view of a field fitted to the lens is also the view of that
      // field, which is asked for next)
      if (frame === null)
        client.setQueryData(
          key({ half: view.half, centre: [view.centre[0], view.centre[1]] }),
          view,
        );
      return view;
    },
  });
}

// A view of a lens (see useLensView)
export type LensView = NonNullable<ReturnType<typeof useLensView>['data']>;

// A galaxy of options of a block of a project as the library describes it:
// the parameters it has, and its problems; the last stays while the next
// comes
export function useGalaxyParameters(project: string, galaxy: Record<string, unknown> | undefined) {
  return useQuery({
    queryKey: keys.view('parameters', project, JSON.stringify(galaxy ?? null)),
    enabled: galaxy !== undefined,
    placeholderData: keepPreviousData,
    retry: false,
    queryFn: ({ signal }) =>
      call('post', '/parameters', { signal, body: { project, galaxy: galaxy ?? {} } }),
  });
}

// The problems of the options of a galaxy at the values of its parameters
// (e.g. a largest height that cuts the density of a disk; see the server's
// check_galaxy_values); the last stay while the next come
export function useGalaxyValuesCheck(
  project: string,
  galaxy: Record<string, unknown> | undefined,
  properties: Record<string, unknown>,
) {
  return useQuery({
    queryKey: keys.view(
      'galaxy-values',
      project,
      JSON.stringify(galaxy ?? null),
      JSON.stringify(properties),
    ),
    enabled: galaxy !== undefined,
    placeholderData: keepPreviousData,
    retry: false,
    queryFn: ({ signal }) =>
      call('post', '/galaxies/check-values', {
        signal,
        body: { project, galaxy: galaxy ?? {}, properties },
      }),
  });
}

// A render of a galaxy of options of a block of a project at values of its
// parameters (see the server's /views/galaxy): its maps by name (light,
// velocity, vx, vy, dispersion, of all and '{component}/{map}'), the size
// of its pixels and their number across, its curves by name (with
// 'radius') and the problems of those not drawn; the last stays while the
// next comes
export interface GalaxyRender extends GalaxyRenderInfo {
  maps: Record<string, Float32Array>;
}

// The light of a galaxy in 3d, face-on (see the server's
// /views/galaxy-volume): its values (z, y, x; z along its axis), the size
// of its voxels across and along z (arcsec), and the voxel of its plane
export interface GalaxyVolume {
  values: Float32Array;
  shape: [number, number, number];
  step: number;
  depthStep: number;
  zero: number;
}

// What the renders of a screen are of, for the Activity drawer (e.g. the
// name of a galaxy): given by the screen, and no part of their keys
export const RenderLabel = createContext<string | undefined>(undefined);

export function useGalaxyVolume(
  project: string,
  galaxy: Record<string, unknown> | undefined,
  properties: Record<string, unknown>,
  size = 96,
  enabled = true,
) {
  const label = useContext(RenderLabel);
  return useQuery({
    queryKey: keys.view(
      'galaxy-volume',
      project,
      JSON.stringify(galaxy ?? null),
      JSON.stringify(properties),
      size,
    ),
    enabled: enabled && galaxy !== undefined,
    placeholderData: keepPreviousData,
    retry: false,
    queryFn: async ({ signal }): Promise<GalaxyVolume> => {
      const { header, arrays } = await call('post', '/views/galaxy-volume', {
        signal,
        body: { project, galaxy: galaxy ?? {}, properties, size, label },
      });
      return {
        values: arrays.get('light')!,
        shape: header.arrays[0].shape as [number, number, number],
        step: header.step,
        depthStep: header.depth_step,
        zero: header.zero,
      };
    },
  });
}

// An extra output of a galaxy rendered (see the server's /views/galaxy-extra)
interface GalaxyExtra {
  values: Float32Array;
  shape: number[];
  title: string;
  description: string;
  unit: string;
  step: number;
  depthStep: number | null;
  centre: [number, number];
}

export function useGalaxyExtra(
  project: string,
  galaxy: Record<string, unknown> | undefined,
  properties: Record<string, unknown>,
  extra: { name: string; ids: Record<string, string> } | null,
  view: 'sky' | 'face-on' | 'edge-on' = 'sky',
  size = 128,
) {
  const label = useContext(RenderLabel);
  return useQuery({
    queryKey: keys.view(
      'galaxy-extra',
      project,
      JSON.stringify(galaxy ?? null),
      JSON.stringify(properties),
      JSON.stringify(extra),
      view,
      size,
    ),
    enabled: galaxy !== undefined && extra !== null,
    placeholderData: keepPreviousData,
    retry: false,
    queryFn: async ({ signal }): Promise<GalaxyExtra> => {
      const { header, arrays } = await call('post', '/views/galaxy-extra', {
        signal,
        body: {
          project,
          galaxy: galaxy ?? {},
          properties,
          name: extra?.name ?? '',
          ids: extra?.ids ?? {},
          view,
          size,
          label,
        },
      });
      return {
        values: arrays.get(header.name)!,
        shape: header.arrays[0].shape,
        title: header.title,
        description: header.description,
        unit: header.unit,
        step: header.step,
        depthStep: header.depth_step,
        centre: header.centre,
      };
    },
  });
}

// (over a field of a width and centre, if given, see GalaxyField; else
// about the galaxy)
export function useGalaxyRender(
  project: string,
  galaxy: Record<string, unknown> | undefined,
  properties: Record<string, unknown>,
  view: 'sky' | 'face-on' | 'edge-on',
  size = 160,
  field: GalaxyField | null = null,
) {
  const label = useContext(RenderLabel);
  return useQuery({
    queryKey: keys.view(
      'galaxy',
      project,
      JSON.stringify(galaxy ?? null),
      JSON.stringify(properties),
      view,
      size,
      JSON.stringify(field),
    ),
    enabled: galaxy !== undefined,
    placeholderData: keepPreviousData,
    retry: false,
    queryFn: async ({ signal }): Promise<GalaxyRender> => {
      const { header, arrays } = await call('post', '/views/galaxy', {
        signal,
        body: {
          project,
          galaxy: galaxy ?? {},
          properties,
          view,
          size,
          label,
          field: field?.width ?? null,
          centre: field?.centre ?? null,
        },
      });
      return { ...header, maps: Object.fromEntries(arrays) };
    },
  });
}

// A small render of a galaxy as seen: for its curves, its extra outputs
// and the scales of its mass
export function useGalaxyCurves(
  project: string,
  galaxy: Record<string, unknown> | undefined,
  properties: Record<string, unknown>,
) {
  return useGalaxyRender(project, galaxy, properties, 'sky', 64);
}

// A setup of a project of the given options (e.g. as it is edited), as
// the library describes it (see the server's /setups/describe): its
// parameters, each with the properties its layers give it and the file of
// the layer that does, and its problems; the last stays while the next
// comes
export function useSetupDescription(path: string, setup: Record<string, unknown> | undefined) {
  return useQuery(setupDescriptionQuery(path, setup));
}

function setupDescriptionQuery(path: string, setup: Record<string, unknown> | undefined) {
  return {
    queryKey: keys.view('setup', path, JSON.stringify(setup ?? null)),
    enabled: setup !== undefined,
    placeholderData: keepPreviousData,
    retry: false,
    queryFn: ({ signal }: { signal: AbortSignal }) =>
      call('post', '/setups/describe', { signal, body: { path, setup: setup ?? {} } }),
  };
}

// The field of a render of a galaxy: its width and its centre (x, y;
// arcsec, as the model measures positions)
type GalaxyField = { width: number; centre: [number, number] };
