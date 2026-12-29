// What the page reads from the server and changes on it, with the keys of
// its cache (which the events of the server refresh, see
// app/liveEvents.ts).
import {
  keepPreviousData,
  useMutation,
  useQueries,
  useQuery,
  useQueryClient,
  type QueryClient,
} from '@tanstack/react-query';
import { createContext, useContext, useRef, useSyncExternalStore } from 'react';
import { api, checked, data } from './client';
import type { components, operations } from './contract';
import { decodeFrame } from './frames';
import { triedAgain } from './madeCubes';

export const keys = {
  projects: ['projects'],
  project: (path: string) => ['project', path],
  piece: (path: string) => ['piece', path],
  folder: (path: string) => ['folder', path],
  description: (path: string, reading: string) => ['description', path, reading],
  preparation: (path: string) => ['preparation', path],
  view: (...parts: (string | number)[]) => ['view', ...parts],
  jobs: ['jobs'],
  renders: ['renders'],
  running: ['running'] as const,
};

// The paths of the projects of the workspace
export function useProjects() {
  return useQuery({ queryKey: keys.projects, queryFn: () => data(api.GET('/api/v1/projects')) });
}

// A piece that a project may not have (e.g. the params block of the same
// name as a galaxy): asked for only if the project has it (exists;
// undefined: not known yet), so that a missing one is no error
export function useOptionalPiece(path: string, exists: boolean | undefined) {
  const piece = useQuery({ ...pieceQuery(exists === true ? path : null), retry: false });
  return {
    data: exists ? piece.data : undefined,
    isPending: exists === undefined || (exists && piece.isPending),
    error: exists ? piece.error : null,
  };
}

// A project: its blocks by folder (their names), and its runs
export function useProject(path: string | null) {
  return useQuery(projectQuery(path));
}

// The query of a project (none: of no path)
function projectQuery(path: string | null) {
  return {
    queryKey: keys.project(path ?? ''),
    enabled: path !== null,
    queryFn: () =>
      data(api.GET('/api/v1/projects/{path}', { params: { path: { path: path ?? '' } } })),
  };
}

// The file of a block of a project by its folder and name: the one the
// project lists (YAML or JSON), or the YAML file of a new one (as
// joinPath, which this module cannot import: it imports this module)
export function blockPath(
  project: string,
  info: ProjectInfo | undefined,
  folder: string,
  name: string,
): string {
  const file = `${folder}/${name}.yaml`;
  return info?.files?.[folder]?.[name] ?? (project === '.' ? file : `${project}/${file}`);
}

// The file of a block of a project (see blockPath), as the project is read
export function useBlockPath(project: string, folder: string, name: string): string {
  return blockPath(project, useProject(project).data, folder, name);
}

// A block of a project (a piece): its options
export function usePiece(path: string | null) {
  return useQuery(pieceQuery(path));
}

// Pieces of the workspace (as usePiece), in their order (undefined until
// read; none of a path not given)
export function usePieces(paths: (string | null)[]) {
  return useQueries({ queries: keyed(paths.map(pieceQuery)) }).map((result) => result.data);
}

// Queries side by side: each that asks nothing (e.g. of no path) has a key
// of its own, for they would all have the same
function keyed<Q extends { queryKey: readonly unknown[]; enabled?: boolean }>(queries: Q[]): Q[] {
  return queries.map((query, i) =>
    query.enabled === false ? { ...query, queryKey: ['none', i] } : query,
  );
}

// The query of a piece (none: of no path)
function pieceQuery(path: string | null) {
  return {
    queryKey: keys.piece(path ?? ''),
    enabled: path !== null,
    queryFn: () =>
      data(api.GET('/api/v1/pieces/{path}', { params: { path: { path: path ?? '' } } })),
  };
}

// Read blocks of a project again, as their files are now: the path and the
// content of each, in their order (no content: the project has none)
export function useReadBlocks(project: string) {
  const client = useQueryClient();
  return async (blocks: { folder: string; name: string }[]) => {
    const info = await client.fetchQuery({ ...projectQuery(project), staleTime: 0 });
    return Promise.all(
      blocks.map(async ({ folder, name }) => {
        const path = blockPath(project, info, folder, name);
        const there = info.pieces[folder]?.includes(name);
        return {
          path,
          content: there
            ? await client.fetchQuery({ ...pieceQuery(path), staleTime: 0 })
            : undefined,
        };
      }),
    );
  };
}

// A folder of the workspace: its folders and files, asked for again each
// time it is opened (files come to it from outside the page)
export function useFolder(path: string) {
  return useQuery({
    queryKey: keys.folder(path),
    staleTime: 0,
    queryFn: () => data(api.GET('/api/v1/folders/{path}', { params: { path: { path } } })),
  });
}

// A convention of velocities (see the library's DopplerConvention): of
// those made of a rest, or that a header leaves ambiguous (which the
// library takes only some of)
export type Velocity = components['schemas']['DopplerConvention'];
// (what the values of a spectral axis whose header gives it a type FITS
// does not define are said to be; see the server's describe)
export type SpectralKindOption = NonNullable<
  NonNullable<
    operations['describe_api_v1_describe__path__get']['parameters']['query']
  >['spectral_kind']
>;

// The medium of wavelengths (see the library's Medium)
export type Medium = components['schemas']['Medium'];

// How the spectral axis of a cube is read where its header does not say,
// as the option spectral of a dataset (see the library's SpectralReading):
// as velocities of a rest (of wavelengths or frequencies), of the
// convention of velocities its header leaves ambiguous, as the kind given
// of an axis whose type FITS does not define (or none), in the unit given
// of one whose header gives none (or one not valid), and of the medium of
// the wavelengths of optical velocities
export type SpectralOptions = {
  rest?: string;
  convention?: Velocity;
  kind?: SpectralKindOption;
  unit?: string;
  medium?: Medium;
};

// How a file of data is read, as a dataset of it reads it (see the
// server's _reading): its spectral axis, and the unit of its values
// (instead of BUNIT; null: that of its header). Every view of a cube reads
// it alike, so that their channels are the same (a rest may reverse them).
// Of an array of several images, which of them (none: it is one)
export type Reading = { spectral: SpectralOptions; dataUnit: string | null; plane?: number };

// The query of a reading (see the server's _reading), and its part of the
// keys of the views
function readingQuery(reading: Reading | null) {
  const spectral = reading?.spectral ?? {};
  return {
    ...(spectral.rest ? { spectral_rest: spectral.rest } : {}),
    ...(spectral.convention ? { spectral_convention: spectral.convention } : {}),
    ...(spectral.kind ? { spectral_kind: spectral.kind } : {}),
    ...(spectral.unit ? { spectral_unit: spectral.unit } : {}),
    ...(spectral.medium ? { spectral_medium: spectral.medium } : {}),
    ...(reading?.dataUnit ? { unit: reading.dataUnit } : {}),
    ...(reading?.plane !== undefined ? { plane: reading.plane } : {}),
  };
}

// A map as its header has it: an array of a file, or, of one of several
// images, one of them
export interface MapSource {
  path: string;
  hdu: number;
  plane?: number;
}

function mapReading({ plane }: MapSource): Reading | null {
  return plane === undefined ? null : { spectral: {}, dataUnit: null, plane };
}

function readingKey(reading: Reading | null): string {
  return JSON.stringify(readingQuery(reading));
}

// The arrays of a file of data, from its headers, its spectral axis read
// so (see Reading)
export function useDescription(path: string | null, reading: Reading | null = null) {
  return useQuery({
    queryKey: keys.description(path ?? '', readingKey(reading)),
    enabled: path !== null,
    // (the description of the same file stays while another convention or
    // rest is read; never that of another file)
    placeholderData: (previous, query) => (query?.queryKey[1] === path ? previous : undefined),
    queryFn: () => describe(path ?? '', reading),
  });
}

// The header of an array (an HDU) of a file of data, as it is in the file
// (null: none asked for)
export function useHeader(path: string | null, hdu: number) {
  return useQuery({
    queryKey: ['header', path ?? '', hdu],
    enabled: path !== null,
    queryFn: () =>
      data(
        api.GET('/api/v1/header/{path}', {
          params: { path: { path: path ?? '' }, query: { hdu } },
        }),
      ),
  });
}

// The descriptions of several files, each read so (as useDescription), as
// a lookup by both: its arrays once described, or why it cannot be, and
// whether they are of that reading (current). While a file is read again (e.g.
// with another rest), its last description stays, not current: what shows
// it stays, and nothing judges it (e.g. its problems are of the inputs it
// was read with).
export function useDescriptions(files: { path: string; reading?: Reading | null }[]) {
  const keyOf = (path: string, reading: Reading | null) =>
    JSON.stringify([path, readingKey(reading)]);
  const unique = new Map(
    files.map(({ path, reading = null }) => [keyOf(path, reading), { path, reading }]),
  );
  const results = useQueries({
    queries: [...unique.values()].map(({ path, reading }) => ({
      queryKey: keys.description(path, readingKey(reading)),
      queryFn: () => describe(path, reading),
    })),
  });
  const last = useRef(new Map<string, NonNullable<(typeof results)[number]['data']>>());
  const byKey = new Map([...unique.keys()].map((key, i) => [key, results[i]]));
  for (const [key, { path }] of unique) {
    const found = byKey.get(key)?.data;
    if (found) last.current.set(path, found);
  }
  return (path: string, reading: Reading | null = null) => {
    const result = byKey.get(keyOf(path, reading));
    return {
      arrays: result?.data ?? last.current.get(path),
      error: result?.error?.message,
      current: result?.data !== undefined,
    };
  };
}

function describe(path: string, reading: Reading | null) {
  return data(
    api.GET('/api/v1/describe/{path}', {
      params: { path: { path }, query: readingQuery(reading) },
    }),
  );
}

// How a file of data was prepared by the server (null: it was not)
export function usePreparation(path: string | null) {
  return useQuery({
    queryKey: keys.preparation(path ?? ''),
    enabled: path !== null,
    queryFn: () =>
      data(api.GET('/api/v1/preparations/{path}', { params: { path: { path: path ?? '' } } })),
  });
}

// A channel of a cube (an array of a file of data, its spectral axis read
// so): its values (ny, nx), the number of channels of the cube, the
// coordinate of the channel along its spectral axis and its unit (null if
// unknown), and the range of the values of the cube for colours.
// The channel shown before stays while the next one comes; without a
// path, none.
export function useChannel(
  path: string | null,
  hdu: number,
  channel: number,
  reading: Reading | null = null,
) {
  return useQuery({
    queryKey: keys.view('channel', path ?? '', hdu, channel, readingKey(reading)),
    enabled: path !== null,
    placeholderData: keepPreviousData,
    retry: triedAgain(1),
    queryFn: () => readChannel(path ?? '', hdu, channel, reading),
  });
}

// The data of the queries of a picture, in their order (undefined until
// read), those before staying until all of the next have come, so that it
// changes at once; but not those of something else (of: what they are of,
// e.g. the models shown; null: none stay)
function useTogether<T>(
  results: { data: T | undefined; isLoading: boolean }[],
  of: string | null,
): (T | undefined)[] {
  const last = useRef<{ of: string; data: (T | undefined)[] } | null>(null);
  const data = results.map((result) => result.data);
  if (of === null) return data;
  if (!results.some(({ isLoading }) => isLoading)) last.current = { of, data };
  return last.current?.of === of && last.current.data.length === data.length
    ? last.current.data
    : data;
}

// Channels of several cubes (as useChannel): of each cube (none: none), its
// channels, in their order (undefined until read; those shown before stay
// while the next come, see useTogether)
export function useChannelsOf(
  paths: (string | null)[],
  hdu: number,
  channels: number[],
  of: string,
) {
  const results = useQueries({
    queries: keyed(
      paths.flatMap((path) =>
        channels.map((channel) => ({
          queryKey: keys.view('channel', path ?? '', hdu, channel, readingKey(null)),
          enabled: path !== null,
          retry: triedAgain(1),
          queryFn: () => readChannel(path ?? '', hdu, channel, null),
        })),
      ),
    ),
  });
  const shown = useTogether(results, of);
  return paths.map((_, i) => shown.slice(i * channels.length, (i + 1) * channels.length));
}

// A map (see useChannel, of its one channel)
export function useMap(map: MapSource) {
  return useChannel(map.path, map.hdu, 0, mapReading(map));
}

// The values of maps, in their order (undefined until read; of: of those of
// a picture, see useTogether)
export function useMaps(maps: MapSource[], of: string | null = null) {
  const results = useQueries({
    queries: maps.map((map) => ({
      queryKey: keys.view('channel', map.path, map.hdu, 0, readingKey(mapReading(map))),
      retry: triedAgain(1),
      queryFn: () => readChannel(map.path, map.hdu, 0, mapReading(map)),
    })),
  });
  return useTogether(results, of).map((channel) => channel?.plane.values);
}

async function readChannel(path: string, hdu: number, channel: number, reading: Reading | null) {
  const frame = decodeFrame(
    await data(
      api.GET('/api/v1/views/channel/{path}', {
        params: { path: { path }, query: { hdu, channel, ...readingQuery(reading) } },
        parseAs: 'arrayBuffer',
      }),
    ),
  );
  const { nchannels, spectral, unit, range } = frame.header as {
    nchannels: number;
    spectral: number | null;
    unit: string | null;
    range: [number, number];
  };
  return { plane: frame.arrays[0], nchannels, spectral, unit, range };
}

// What the values of errors are
export type ErrorKind = NonNullable<components['schemas']['ArrayInfo']['holds']>;

// The spectrum of a pixel of a cube, or (none) its total spectrum: the sum
// of its pixels in each channel, of all of them or of a region (x0, x1,
// y0, y1, inclusive), or, of a cube of errors of a kind, the error of that
// sum; and the coordinates of its channels along its spectral axis, read
// so, with their unit
export function useSpectrum(
  path: string,
  hdu: number,
  pixel: [number, number] | null,
  region: [number, number, number, number] | null,
  reading: Reading | null = null,
  enabled = true,
  errors: ErrorKind | null = null,
) {
  return useQuery(spectrumQuery(path, hdu, pixel, region, reading, enabled, errors));
}

// The spectra of cubes (as useSpectrum: each its cube, of array 0, none
// without one), of a pixel, or the sum of all of them (null), in their
// order, with what failed (of: see useTogether)
export function useSpectra(
  paths: (string | undefined)[],
  pixel: [number, number] | null,
  of: string,
) {
  const results = useQueries({
    queries: keyed(
      paths.map((path) => spectrumQuery(path ?? '', 0, pixel, null, null, path !== undefined)),
    ),
  });
  return { spectra: useTogether(results, of), error: errorOf(results) };
}

// What failed of queries (null: nothing)
function errorOf(results: { error: Error | null }[]): Error | null {
  return results.find(({ error }) => error)?.error ?? null;
}

function spectrumQuery(
  path: string,
  hdu: number,
  pixel: [number, number] | null,
  region: [number, number, number, number] | null,
  reading: Reading | null,
  enabled: boolean,
  errors: ErrorKind | null = null,
) {
  const where =
    pixel !== null
      ? { x: pixel[0], y: pixel[1] }
      : region !== null
        ? { x0: region[0], x1: region[1], y0: region[2], y1: region[3] }
        : {};
  const query = { hdu, ...where, ...readingQuery(reading), ...(errors ? { errors } : {}) };
  return {
    queryKey: keys.view(
      'spectrum',
      path,
      hdu,
      pixel?.join() ?? '',
      region?.join() ?? '',
      readingKey(reading),
      errors ?? '',
    ),
    enabled,
    placeholderData: keepPreviousData,
    retry: triedAgain(1),
    queryFn: () =>
      data(api.GET('/api/v1/views/spectrum/{path}', { params: { path: { path }, query } })),
  };
}

// The quick moment maps of a cube, by name, of the voxels where the cube,
// smoothed, is above a signal-to-noise ratio (0: all of them): measured
// as moments, its flux, velocity, dispersion, skewness and kurtosis; or
// of a Gauss-Hermite series fitted to each spectrum, its h3 and h4; its
// spectral axis read so (its channels must be velocities), of a range of
// its channels, if given (the first and the last, inclusive); of a cube
// of an observation, about one of its lines, if given (see Observed)
export function useMoments(
  path: string,
  hdu: number,
  snr: number,
  enabled: boolean,
  method: 'moments' | 'gauss_hermite' = 'moments',
  reading: Reading | null = null,
  line: string | null = null,
  channels: [number, number] | null = null,
) {
  return useQuery(
    momentsQuery(path, hdu, snr, enabled, method, reading, null, line, null, channels),
  );
}

// The quick moment maps of several cubes (as useMoments: each its cube, of
// array 0, as measured, the cube of the data that it is a model of, and
// that of the errors of these or of its own; none: none), in their order;
// about a line of theirs, if given
export function useMomentsOf(
  cubes: { path: string | undefined; snr: number; data: string | null; error: string | null }[],
  line: string | null,
  of: string,
) {
  const results = useQueries({
    queries: keyed(
      cubes.map(({ path, snr, data, error }) =>
        momentsQuery(
          path ?? '',
          0,
          snr,
          path !== undefined,
          'moments',
          null,
          data,
          line,
          error,
          null,
        ),
      ),
    ),
  });
  return { moments: useTogether(results, of), error: errorOf(results) };
}

function momentsQuery(
  path: string,
  hdu: number,
  snr: number,
  enabled: boolean,
  method: 'moments' | 'gauss_hermite',
  reading: Reading | null,
  dataPath: string | null,
  line: string | null,
  error: string | null,
  channels: [number, number] | null,
) {
  const range = channels ? { c0: channels[0], c1: channels[1] } : {};
  const query = {
    hdu,
    snr,
    method,
    ...readingQuery(reading),
    ...(dataPath ? { data: dataPath } : {}),
    ...(line ? { line } : {}),
    ...(error ? { error } : {}),
    ...range,
  };
  return {
    queryKey: keys.view(
      'moments',
      path,
      hdu,
      snr,
      method,
      readingKey(reading),
      dataPath ?? '',
      line ?? '',
      error ?? '',
      channels?.join() ?? '',
    ),
    enabled,
    placeholderData: keepPreviousData,
    retry: triedAgain(1),
    queryFn: async () =>
      decodeFrame(
        await data(
          api.GET('/api/v1/views/moments/{path}', {
            params: { path: { path }, query },
            parseAs: 'arrayBuffer',
          }),
        ),
      ).arrays,
  };
}

// A run of a project (see the server's /runs): its manifest (its task,
// status, times and products), asked again as the server says it changed
export function useRun(path: string | null) {
  return useQuery(runQuery(path));
}

// The manifests of several runs (as useRun), in their order (undefined
// until read)
export function useRuns(paths: string[]) {
  return useQueries({ queries: keyed(paths.map(runQuery)) }).map((result) => result.data);
}

// The query of the manifest of a run (none: of no path)
function runQuery(path: string | null) {
  return {
    queryKey: ['run', path ?? ''],
    enabled: path !== null,
    // (a run just made has no manifest yet: its event asks again)
    retry: false,
    queryFn: () => data(api.GET('/api/v1/runs/{path}', { params: { path: { path: path ?? '' } } })),
  };
}

// The text of a file of the workspace (e.g. the log of a run), asked again
// every few seconds while it may grow (none: once), and as its version
// changes (e.g. the time its run was last written)
export function useFileText(path: string | null, every: number | false = false, version = '') {
  return useQuery({
    queryKey: ['file', path ?? '', version],
    enabled: path !== null,
    refetchInterval: every,
    queryFn: () => readText(path ?? ''),
  });
}

async function readText(path: string): Promise<string> {
  const { data: text } = checked(
    await api.GET('/api/v1/files/{path}', { params: { path: { path } }, parseAs: 'text' }),
  );
  return text ?? '';
}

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
      data(api.POST('/api/v1/views/run-curves', { signal, body: { run, galaxy, samples: 100 } })),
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
      data(
        api.POST('/api/v1/views/setup-curves', {
          signal,
          body: { path, setup: setup ?? {}, galaxy },
        }),
      ),
  });
}

// The texts of the products of a kind of runs, in their order (e.g. the
// result of each of their fits; null of a run without one, undefined until
// read), read again as each run's manifest changes (see useRun)
export function useRunProductTexts(runs: string[], kind: string): (string | null | undefined)[] {
  const manifests = useQueries({
    // (none of a run not known: '')
    queries: keyed(runs.map((run) => runQuery(run === '' ? null : run))),
  });
  const paths = runs.map((run, i) => {
    const product = manifests[i]?.data?.products.find((p) => p.kind === kind);
    return product
      ? { path: `${run}/${String(product.path)}`, version: manifests[i].data!.updated }
      : null;
  });
  return useQueries({
    queries: keyed(
      paths.map((at) => ({
        queryKey: ['file', at?.path ?? '', at?.version ?? ''],
        enabled: at !== null,
        queryFn: () => readText(at?.path ?? ''),
      })),
    ),
  }).map((result, i) => {
    const isKnown = runs[i] === '' || manifests[i].data !== undefined || manifests[i].isError;
    return (isKnown && paths[i] === null) || result.isError ? null : result.data;
  });
}

// Whether each of some runs of fits has a result, by their folders
// (undefined until known)
export function useRunsWithResults(runs: string[]): Map<string, boolean | undefined> {
  const manifests = useQueries({ queries: keyed(runs.map(runQuery)) });
  return new Map(
    runs.map((run, i) => [
      run,
      manifests[i]?.isError
        ? false
        : manifests[i]?.data?.products.some((product) => product.kind === 'fit_result'),
    ]),
  );
}

export function useJobs() {
  return useQuery({ queryKey: keys.jobs, queryFn: () => data(api.GET('/api/v1/jobs')) });
}

// Stop a job (that runs, or waits)
export function useStopJob() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (id: string) =>
      data(api.POST('/api/v1/jobs/{id_}/stop', { params: { path: { id_: id } } })),
    onSuccess: () => client.invalidateQueries({ queryKey: keys.jobs }),
  });
}

// The runs that are running, the oldest first, whoever started them (jobs
// of the server, the command line), each with the last report of its
// progress (kept by the events of the server)
export type RunningRun = Omit<components['schemas']['RunningInfo'], 'report'> & {
  report: FitReport | null;
};

function runningQuery<T>(select: (runs: RunningRun[]) => T) {
  return {
    queryKey: keys.running,
    queryFn: async () => (await data(api.GET('/api/v1/running'))) as RunningRun[],
    select,
  };
}

export function useRunning(): RunningRun[] {
  return useQuery(runningQuery((runs) => runs)).data ?? [];
}

// Their folders alone (the same ones while they report their progress)
export function useRunningPaths(): string[] {
  return useQuery(runningQuery(pathsOf)).data ?? NONE;
}

const NONE: string[] = [];
const pathsOf = (runs: RunningRun[]) => runs.map(({ run }) => run);

// The last report of the progress of a run that is running (null: none yet,
// or it is not running)
export function useRunProgress(run: string | null): FitReport | null {
  return (
    useQuery(runningQuery((runs) => runs.find((one) => one.run === run)?.report ?? null)).data ??
    null
  );
}

// Stop a run that is running (its folder), or pause it, which a job that
// resumes it goes on with
export function useStopRun() {
  return useMutation({
    mutationFn: async ({ run, pause = false }: { run: string; pause?: boolean }) => {
      checked(
        await api.POST('/api/v1/running/{path}/stop', {
          params: { path: { path: run }, query: { pause } },
        }),
      );
    },
  });
}

// End the pause of a run (its folder): it is then stopped
export function useEndPause() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: async (run: string) => {
      checked(await api.DELETE('/api/v1/pauses/{path}', { params: { path: { path: run } } }));
    },
    onSuccess: (_, run) => client.invalidateQueries({ queryKey: ['run', run] }),
  });
}

// The renders that run long (refreshed by the events of the server)
export function useRenders() {
  return useQuery({ queryKey: keys.renders, queryFn: () => data(api.GET('/api/v1/renders')) });
}

// Cancel a render: dropped if it waits, stopped if it runs
export function useCancelRender() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (id: string) =>
      data(api.POST('/api/v1/renders/{id_}/cancel', { params: { path: { id_: id } } })),
    onSuccess: () => client.invalidateQueries({ queryKey: keys.renders }),
  });
}

// A job (refreshed as its state changes, by the events of the server)
export function useJob(id: string | null) {
  return useQuery({
    queryKey: [...keys.jobs, id ?? ''],
    enabled: id !== null,
    queryFn: () => data(api.GET('/api/v1/jobs/{id_}', { params: { path: { id_: id ?? '' } } })),
  });
}

// Run a task of the library as a job of the server; resolves to the job
export function useSubmitJob() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (job: components['schemas']['JobRequest']) =>
      data(api.POST('/api/v1/jobs', { body: job })),
    onSuccess: () => client.invalidateQueries({ queryKey: keys.jobs }),
  });
}

// The devices of the machine of the server that evaluate models (see the
// server's /devices), asked again now and then for their free memory
export function useDevices() {
  return useQuery({
    queryKey: ['devices'],
    refetchInterval: 15_000,
    queryFn: () => data(api.GET('/api/v1/devices')),
  });
}

// Keep the files of a preview of prep (see the server's JobRequest);
// resolves to the job, of the files kept
export function useKeepJob() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (id: string) =>
      data(api.POST('/api/v1/jobs/{id_}/keep', { params: { path: { id_: id } } })),
    onSuccess: () => client.invalidateQueries({ queryKey: keys.jobs }),
  });
}

// Delete a file of data of a project (refused while the project names it)
export function useDeleteData() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: async (path: string) => {
      checked(await api.DELETE('/api/v1/data/{path}', { params: { path: { path } } }));
    },
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: ['folder'] });
      void client.invalidateQueries({ queryKey: ['description'] });
      void client.invalidateQueries({ queryKey: ['preparation'] });
    },
  });
}

// Make a project in a folder of the workspace
export function useCreateProject() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (path: string) => data(api.POST('/api/v1/projects', { body: { path } })),
    onSuccess: () => client.invalidateQueries({ queryKey: keys.projects }),
  });
}

// Copy a file of data of the workspace into a project; resolves to the
// path of the copy
export function useImportData(project: string) {
  return useMutation({
    mutationFn: (path: string) => data(api.POST('/api/v1/imports', { body: { project, path } })),
  });
}

// The setups described and evaluated anew, as a piece that they may name
// is written, made or deleted (by its path): their keys have their options
// alone, not those of their pieces. Those on the screen are asked again,
// the others forgotten, so that none shows the old values first. (A setup
// that is written itself has another key.)
function renewSetups(client: QueryClient, path: string) {
  for (const view of ['setup', 'setup-observed', 'setup-curves']) {
    const others = {
      queryKey: keys.view(view),
      predicate: (query: { queryKey: readonly unknown[] }) => query.queryKey[2] !== path,
    };
    client.removeQueries({ ...others, type: 'inactive' });
    void client.invalidateQueries(others);
  }
}

// Make a block of a project: with its content (its options), or from the
// template of its folder
export function useCreateBlock(project: string) {
  const client = useQueryClient();
  return useMutation({
    mutationFn: ({
      folder,
      name,
      content,
    }: {
      folder: string;
      name: string;
      content?: Record<string, unknown>;
    }) => data(api.POST('/api/v1/pieces', { body: { project, folder, name, content } })),
    onSuccess: (path, { content }) => {
      // (as made, until read: e.g. as its screen shows it)
      if (content) client.setQueryData(keys.piece(path), content);
      renewSetups(client, path);
      return client.invalidateQueries({ queryKey: keys.project(project) });
    },
  });
}

// Copy a block of a project (by its path) under a new name (see the
// server's /copies); resolves to the copy, once the project has it
export function useCopyBlock(project: string) {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (path: string) => data(api.POST('/api/v1/copies', { body: { path } })),
    onSuccess: () => client.invalidateQueries({ queryKey: keys.project(project) }),
  });
}

// Move a project to another folder of the workspace; resolves to it
export function useRenameProject() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: ({ path, to }: { path: string; to: string }) =>
      data(
        api.PATCH('/api/v1/projects/{path}', { params: { path: { path } }, body: { path: to } }),
      ),
    onSuccess: () => client.invalidateQueries({ queryKey: keys.projects }),
  });
}

// Update a project made with an older GBKFIT, beside a copy of it as it
// was; all that was read is read again
export function useMigrateProject() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (path: string) => data(api.POST('/api/v1/migrations', { body: { path } })),
    onSuccess: () => client.invalidateQueries(),
  });
}

// Delete a project and all its files
export function useDeleteProject() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: async (path: string) => {
      checked(await api.DELETE('/api/v1/projects/{path}', { params: { path: { path } } }));
    },
    onSuccess: () => client.invalidateQueries({ queryKey: keys.projects }),
  });
}

// The blocks of a project that name one of its blocks (by its path): their
// folders and names
export function useReferences(path: string | null) {
  return useQuery({
    queryKey: ['references', path ?? ''],
    enabled: path !== null,
    queryFn: () =>
      data(api.GET('/api/v1/references/{path}', { params: { path: { path: path ?? '' } } })),
  });
}

// Rename a block of a project (by its path, its folder and its name), and
// the blocks that name it with it; resolves to its new path
export function useRenameBlock(project: string) {
  const client = useQueryClient();
  return useMutation({
    mutationFn: ({ path, to }: { path: string; folder: string; from: string; to: string }) =>
      data(api.PATCH('/api/v1/pieces/{path}', { params: { path: { path } }, body: { name: to } })),
    onSuccess: (renamed, { path, folder, from, to }) => {
      // (the block is known by its new name at once, as it was by its old,
      // while the project is read again: what shows it neither shows its
      // old name again nor reads it again; so are the params block of a
      // galaxy or a lens, and the runs of a fit, which the server renames
      // with it)
      const info = client.getQueryData<ProjectInfo>(keys.project(project));
      const oldRuns =
        folder === 'setups'
          ? (info?.runs ?? []).filter((run) => run.setup === from).map((run) => run.path)
          : [];
      const oldParams =
        info && VALUED.includes(folder) && info.pieces.params?.includes(from)
          ? blockPath(project, info, 'params', from)
          : null;
      const newParams = oldParams && renamedFile(oldParams, from, to);
      const moved = (oldPath: string, newPath: string) => {
        const piece = client.getQueryData(keys.piece(oldPath));
        if (piece !== undefined) client.setQueryData(keys.piece(newPath), piece);
      };
      moved(path, renamed);
      if (oldParams && newParams) moved(oldParams, newParams);
      client.setQueryData<ProjectInfo>(keys.project(project), (info) => {
        const named = info && withRenamed(info, folder, from, to, renamed);
        return named && newParams ? withRenamed(named, 'params', from, to, newParams) : named;
      });
      client.invalidateQueries({ queryKey: keys.project(project) });
      forgetRuns(client, project, oldRuns);
      // (but of their old paths, which name nothing now)
      const gone = [path, oldParams];
      const named = (query: { queryKey: readonly unknown[] }) =>
        !gone.includes(query.queryKey[1] as string);
      client.invalidateQueries({ queryKey: ['piece'], predicate: named });
      client.invalidateQueries({ queryKey: ['references'], predicate: named });
    },
  });
}

type ProjectInfo = components['schemas']['ProjectInfo'];

// The folders of the blocks whose values the Studio keeps in the params
// block of their name (e.g. the galaxy disk in params/disk.yaml); the
// server renames and deletes that block with them
const VALUED = ['galaxies', 'lenses'];

// The file of a block renamed (from its file): of the same folder and
// format
function renamedFile(file: string, from: string, to: string): string {
  const format = file.slice(file.lastIndexOf('.'));
  return `${file.slice(0, -(from + format).length)}${to}${format}`;
}

// A project as it is once a block of a folder of it is renamed, as far as
// its lists say (its blocks, their files, types and times, and the runs of
// a fit; the rest is as it is read again)
function withRenamed(
  info: ProjectInfo,
  folder: string,
  from: string,
  to: string,
  file: string,
): ProjectInfo {
  // (what a list of the folder, by name, says of the block, by its new name)
  const renamed = (byFolder: Record<string, Record<string, string>>) => {
    const { [from]: value, ...others } = byFolder[folder] ?? {};
    return value === undefined ? byFolder : { ...byFolder, [folder]: { ...others, [to]: value } };
  };
  const runs = info.runs.map((run) => {
    if (folder !== 'setups' || run.setup !== from) return run;
    const tail = `${from}/${run.number}`;
    return { ...run, setup: to, path: `${run.path.slice(0, -tail.length)}${to}/${run.number}` };
  });
  return {
    ...info,
    runs,
    pieces: {
      ...info.pieces,
      [folder]: (info.pieces[folder] ?? []).map((name) => (name === from ? to : name)),
    },
    files: renamed({ ...info.files, [folder]: { ...info.files?.[folder], [from]: file } }),
    types: renamed(info.types),
    modified: renamed(info.modified),
  };
}

// Delete a block of a project (by its path); a fit with its runs, given,
// or without them
export function useDeleteBlock(project: string) {
  const client = useQueryClient();
  return useMutation({
    mutationFn: async ({ path, runs }: { path: string; runs: string[] }) => {
      checked(
        await api.DELETE('/api/v1/pieces/{path}', {
          params: { path: { path }, query: { runs: runs.length > 0 } },
        }),
      );
    },
    onSuccess: (_, { path, runs }) => {
      client.invalidateQueries({ queryKey: keys.project(project) });
      client.removeQueries({ queryKey: keys.piece(path) });
      forgetRuns(client, project, runs);
      renewSetups(client, path);
      // (but of the piece, which names nothing now)
      client.invalidateQueries({
        queryKey: ['references'],
        predicate: (query) => query.queryKey[1] !== path,
      });
    },
  });
}

// Delete a run of a fit of a project (by its folder)
export function useDeleteRun(project: string) {
  const client = useQueryClient();
  return useMutation({
    mutationFn: async (run: string) => {
      checked(await api.DELETE('/api/v1/runs/{path}', { params: { path: { path: run } } }));
    },
    onSuccess: (_, run) => forgetRuns(client, project, [run]),
  });
}

// Runs of a project are gone from their folders (deleted, or moved as their
// fit is renamed): what was read of them goes (the next run of a fit takes
// the number of a last one deleted), and the comparisons are read again
function forgetRuns(client: QueryClient, project: string, runs: string[]) {
  if (runs.length === 0) return;
  client.setQueryData<ProjectInfo>(
    keys.project(project),
    (info) => info && { ...info, runs: info.runs.filter((run) => !runs.includes(run.path)) },
  );
  const gone = (part: unknown) =>
    typeof part === 'string' && runs.some((run) => part === run || part.startsWith(`${run}/`));
  client.removeQueries({ predicate: (query) => query.queryKey.some(gone) });
  client.invalidateQueries({ queryKey: keys.project(project) });
  client.invalidateQueries({
    queryKey: ['piece'],
    predicate: (query) => String(query.queryKey[1]).includes('comparisons/'),
  });
  client.invalidateQueries({ queryKey: ['fitted', project] });
}

// The JSON Schema of the configurations of GBKFIT (see the server's
// /schema), which the forms of the blocks are made of; it changes with
// the library alone
export function useSchema() {
  return useQuery({
    queryKey: ['schema'],
    staleTime: Infinity,
    queryFn: () => data(api.GET('/api/v1/schema')),
  });
}

// The folders of the pieces and setups of projects, each with the family
// of its pieces in the schema, if any (see the server's /piece-folders)
export function usePieceFolders() {
  return useQuery({
    queryKey: ['piece-folders'],
    staleTime: Infinity,
    queryFn: () => data(api.GET('/api/v1/piece-folders')),
  });
}

// The emission lines of the catalogue of GBKFIT ({name, rest}; see the
// server's /lines), which emissions name
export function useLines() {
  return useQuery({
    queryKey: ['lines'],
    staleTime: Infinity,
    queryFn: () => data(api.GET('/api/v1/lines')),
  });
}

// The lines of the catalogue with their rests in each of some units of a
// spectral axis, of wavelengths in a medium (see the server's /lines), by
// unit (none of a line of the other kind of rest)
export function useLineRests(
  units: string[],
  medium: Medium | null,
): Record<string, components['schemas']['CatalogueLine'][]> {
  const results = useQueries({
    queries: units.map((unit) => ({
      queryKey: ['lines', unit, medium ?? ''],
      staleTime: Infinity,
      queryFn: () =>
        data(
          api.GET('/api/v1/lines', { params: { query: { unit, ...(medium ? { medium } : {}) } } }),
        ),
    })),
  });
  return Object.fromEntries(units.map((unit, i) => [unit, results[i].data ?? []]));
}

// The velocities (km/s) of the lines of the catalogue from a rest of a
// spectral axis (e.g. '6562.8 Angstrom', in the medium of its
// wavelengths), in its convention (see the server's /lines)
export function useLineVelocities(near: string | null, medium: Medium | null) {
  return useQuery({
    queryKey: ['lines', 'near', near ?? '', medium ?? ''],
    enabled: near !== null,
    staleTime: Infinity,
    queryFn: () =>
      data(
        api.GET('/api/v1/lines', {
          params: { query: { near: near ?? '', ...(medium ? { medium } : {}) } },
        }),
      ),
  });
}

// The types of components (see the server's /components), in the order of
// the library: by its type, its parts in the order people read them, and
// the traits it takes (the types of its traits of each kind, e.g. 'vpt',
// and the directions of its velocity and dispersion traits)
export function useComponentTypes() {
  return useQuery({
    queryKey: ['components'],
    staleTime: Infinity,
    queryFn: () => data(api.GET('/api/v1/components')),
  });
}

// The kinds of fitters of the library (see the server's /fitters), by
// family: what each is and gives, what it needs, whether it evaluates
// points in batches, and what the free elements of its fits take
export function useFitterKinds() {
  return useQuery({
    queryKey: ['fitters'],
    staleTime: Infinity,
    queryFn: () => data(api.GET('/api/v1/fitters')),
  });
}

// The problems of a fitter of options of a piece of a project (see the
// server's /fitters/describe), each at the path of its option
export function useFitterProblems(project: string, fitter: Record<string, unknown> | undefined) {
  return useQuery({
    queryKey: keys.view('fitter-describe', project, JSON.stringify(fitter ?? null)),
    enabled: fitter !== undefined,
    placeholderData: keepPreviousData,
    retry: false,
    queryFn: ({ signal }) =>
      data(
        api.POST('/api/v1/fitters/describe', { signal, body: { project, fitter: fitter ?? {} } }),
      ),
  });
}

// The notes of a project: the text of its README.md ('' if it has none)
export function useNotes(project: string | null) {
  return useQuery({
    queryKey: ['notes', project ?? ''],
    enabled: project !== null,
    queryFn: async () => {
      const read = await api.GET('/api/v1/files/{path}', {
        params: { path: { path: `${project}/README.md` } },
        parseAs: 'text',
      });
      if (read.response.status === 404) return '';
      // (an empty file has no body)
      return checked(read).data ?? '';
    },
  });
}

// Write the notes of a project (its README.md)
export function useSaveNotes(project: string) {
  const client = useQueryClient();
  return useMutation({
    mutationFn: async (text: string) => {
      checked(
        await api.PUT('/api/v1/files/{path}', {
          params: { path: { path: `${project}/README.md` } },
          body: text,
          bodySerializer: (body?: string) => body ?? '',
          headers: { 'Content-Type': 'text/plain' },
        }),
      );
    },
    // (as written, until read again; the project says whether it has
    // notes)
    onSuccess: (_, text) => {
      client.setQueryData(['notes', project], text);
      return Promise.all([
        client.invalidateQueries({ queryKey: ['notes', project] }),
        client.invalidateQueries({ queryKey: keys.project(project) }),
      ]);
    },
  });
}

// The text of a piece of a project of a content, as the project writes it
// (YAML, block style)
export function usePieceText() {
  return useMutation({
    mutationFn: async (content: Record<string, unknown>) => {
      return data(api.POST('/api/v1/piece-text', { body: { content }, parseAs: 'text' }));
    },
  });
}

// Write the options of a block of a project (by its path)
export function useUpdateBlock() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: async ({ path, content }: { path: string; content: Record<string, unknown> }) => {
      checked(
        await api.PUT('/api/v1/pieces/{path}', { params: { path: { path } }, body: content }),
      );
    },
    onSuccess: (_, { path, content }) => {
      // (as written, until read again: the screen shows no old options
      // in between)
      client.setQueryData(keys.piece(path), content);
      client.invalidateQueries({ queryKey: keys.piece(path) });
      renewSetups(client, path);
      // (its type and time, as its project says them; and what uses the
      // blocks that it names, or named)
      client.invalidateQueries({ queryKey: ['project'] });
      client.invalidateQueries({ queryKey: ['references'] });
    },
  });
}

// A PSF of options of a block of a project drawn on pixels of a size
// (arcsec; null: of its own scale), with its width; the last drawn stays
// while the next comes
export function usePsfView(
  project: string,
  options: Record<string, unknown>,
  step: [number, number] | null,
  enabled = true,
) {
  return useQuery({
    queryKey: keys.view('psf', project, JSON.stringify(options), step?.join() ?? ''),
    enabled,
    placeholderData: keepPreviousData,
    retry: false,
    queryFn: ({ signal }) =>
      data(api.POST('/api/v1/views/psf', { signal, body: { project, options, step } })),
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
      ...(await data(
        api.POST('/api/v1/lenses/describe', { signal, body: { project, lens: lens ?? {} } }),
      )),
      of: lens ?? {},
    }),
  });
}

// An observation of options of a piece of a project alone, without data,
// as the library describes it (see the server's /observations/describe):
// its problems, and the options it takes from the data of a fit; of the
// pieces it names too (depends: what they are, read by the caller, which
// its key takes)
export function useObservationDescription(
  project: string,
  observation: Record<string, unknown> | undefined,
  depends: unknown = null,
) {
  return useQuery({
    queryKey: keys.view(
      'observation-describe',
      project,
      JSON.stringify(observation ?? null),
      JSON.stringify(depends),
    ),
    enabled: observation !== undefined,
    placeholderData: keepPreviousData,
    retry: false,
    queryFn: ({ signal }) =>
      data(
        api.POST('/api/v1/observations/describe', {
          signal,
          body: { project, observation: observation ?? {} },
        }),
      ),
  });
}

// The same, once, of an observation by name or of its options: resolves to
// what the library says of it
export function useDescribeObservation(project: string) {
  return useMutation({
    mutationFn: (observation: string | Record<string, unknown>) =>
      data(api.POST('/api/v1/observations/describe', { body: { project, observation } })),
  });
}

// A part that observations share (a PSF, an LSF or a noise) of options of
// a piece of a project as the library describes it: its problems, and of
// an LSF with no error, the units of its widths with their kinds (see the
// server's /observations/parts/describe)
export function usePartDescription(
  project: string,
  family: 'psf' | 'lsf' | 'noise',
  part: Record<string, unknown> | undefined,
) {
  return useQuery({
    queryKey: keys.view('part-describe', project, family, JSON.stringify(part ?? null)),
    enabled: part !== undefined,
    placeholderData: keepPreviousData,
    retry: false,
    queryFn: ({ signal }) =>
      data(
        api.POST('/api/v1/observations/parts/describe', {
          signal,
          body: { project, family, part: part ?? {} },
        }),
      ),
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
      data(
        api.POST('/api/v1/datasets/check', { signal, body: { project, dataset: dataset ?? {} } }),
      ),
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
      data(
        api.POST('/api/v1/datasets/check-values', {
          signal,
          body: { project, dataset: dataset ?? {} },
        }),
      ),
  });
}

// A dataset of a project to look at as a fit has it: its options, its files
// relative to the project
export interface DatasetOf {
  project: string;
  options: Record<string, unknown>;
}

// The quick moment maps of a dataset of a cube (as useMoments, but of its
// values as a fit has them, in its mask, over its errors; see the server's
// dataset_moments), and whether they are of all the voxels it keeps,
// whatever the signal-to-noise ratio, as these are its signal alone (e.g.
// by the mask of its light); none without a dataset
export function useDatasetMoments(
  dataset: DatasetOf | null,
  snr: number,
  method: 'moments' | 'gauss_hermite',
  channels: [number, number] | null,
) {
  return useQuery({
    queryKey: keys.view(
      'dataset-moments',
      dataset?.project ?? '',
      JSON.stringify(dataset?.options ?? null),
      snr,
      method,
      channels?.join() ?? '',
    ),
    enabled: dataset !== null,
    placeholderData: keepPreviousData,
    retry: false,
    queryFn: async ({ signal }) => {
      const body = { project: dataset!.project, dataset: dataset!.options, snr, method, channels };
      const frame = decodeFrame(
        await data(api.POST('/api/v1/datasets/moments', { signal, body, parseAs: 'arrayBuffer' })),
      );
      return {
        arrays: frame.arrays,
        isSignalAlone: (frame.header as { is_signal_alone: boolean }).is_signal_alone,
      };
    },
  });
}

// A map of a dataset as a fit has it (see the server's dataset_map): NaN
// where a value is left out, and its unit there; none without a dataset
export function useDatasetMap(dataset: DatasetOf | null, item: string) {
  return useQuery({
    queryKey: keys.view(
      'dataset-map',
      dataset?.project ?? '',
      JSON.stringify(dataset?.options ?? null),
      item,
    ),
    enabled: dataset !== null,
    placeholderData: keepPreviousData,
    retry: false,
    queryFn: async ({ signal }) => {
      const body = { project: dataset!.project, dataset: dataset!.options, item };
      const frame = decodeFrame(
        await data(api.POST('/api/v1/datasets/map', { signal, body, parseAs: 'arrayBuffer' })),
      );
      return {
        values: frame.arrays[0].values,
        unit: (frame.header as { unit: string | null }).unit,
      };
    },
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
      const view = await data(
        api.POST('/api/v1/views/lens', {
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
        }),
      );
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

// How an LSF is drawn (see the server's LSFRequest): on channels of a
// width (null: of its own scale), of velocities (km/s) at the rest of a
// line (e.g. '6562.8 Angstrom'; null: none, which its widths in a unit of
// wavelength or frequency need), or of another unit (e.g. 'Angstrom', or
// 'pix': channels; null: km/s), its widths in pixels and its Hanning
// smoothing of channels of the data of a width (null: those it is drawn
// on)
export type LsfAt = {
  step: number | null;
  rest: string | null;
  unit: string | null;
  channel: number | null;
};

// An LSF of options of a block of a project drawn as given, with its width
export function useLsfView(
  project: string,
  options: Record<string, unknown>,
  at: LsfAt,
  enabled = true,
) {
  return useQuery({
    queryKey: keys.view(
      'lsf',
      project,
      JSON.stringify(options),
      at.step ?? '',
      at.rest ?? '',
      at.unit ?? '',
      at.channel ?? '',
    ),
    enabled,
    placeholderData: keepPreviousData,
    retry: false,
    queryFn: ({ signal }) =>
      data(api.POST('/api/v1/views/lsf', { signal, body: { project, options, ...at } })),
  });
}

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
      data(api.POST('/api/v1/parameters', { signal, body: { project, galaxy: galaxy ?? {} } })),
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
      data(
        api.POST('/api/v1/galaxies/check-values', {
          signal,
          body: { project, galaxy: galaxy ?? {}, properties },
        }),
      ),
  });
}

// A render of a galaxy of options of a block of a project at values of its
// parameters (see the server's /views/galaxy): its maps by name (light,
// velocity, vx, vy, dispersion, of all and '{component}/{map}'), the size
// of its pixels and their number across, its curves by name (with
// 'radius') and the problems of those not drawn; the last stays while the
// next comes
export interface GalaxyRender {
  maps: Record<string, Float32Array>;
  size: number;
  step: number;
  // (the centre of its maps on the sky, x and y, arcsec)
  centre: [number, number];
  // (its systemic velocity, km/s; null without one)
  vsys: number | null;
  curves: Record<string, (number | null)[]>;
  problems: string[];
  // The extra outputs of its evaluation (see the library's Extras)
  extras: GalaxyExtraInfo[];
  // The scales of the components of its mass
  masses: components['schemas']['MassScaleInfo'][];
}

// An extra output of the evaluation of a galaxy, as a render lists it
export interface GalaxyExtraInfo {
  name: string;
  ids: Record<string, string>;
  title: string;
  description: string;
  unit: string;
  ndim: number;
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
      const frame = decodeFrame(
        await data(
          api.POST('/api/v1/views/galaxy-volume', {
            signal,
            body: { project, galaxy: galaxy ?? {}, properties, size, label },
            parseAs: 'arrayBuffer',
          }),
        ),
      );
      const header = frame.header as { step: number; depth_step: number; zero: number };
      const [array] = frame.arrays;
      return {
        values: array.values,
        shape: array.shape as [number, number, number],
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
      const frame = decodeFrame(
        await data(
          api.POST('/api/v1/views/galaxy-extra', {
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
            parseAs: 'arrayBuffer',
          }),
        ),
      );
      const header = frame.header as {
        title: string;
        description: string;
        unit: string;
        step: number;
        depth_step: number | null;
        centre: [number, number];
      };
      const [array] = frame.arrays;
      return {
        values: array.values,
        shape: array.shape as number[],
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

// The position-velocity diagram of a cube along a slit (see the server's
// /views/pv): its values (channels, positions), its positions (pixels from
// the centre, positive towards the position angle), the coordinates of
// its channels and their unit, and the size of the pixels of the cube
// (arcsec; null if not known)
export interface PVDiagram {
  values: Float32Array;
  positions: number[];
  spectral: number[];
  unit: string | null;
  step: number | null;
}

export function usePV(
  path: string | undefined,
  hdu: number,
  pa: number,
  centre: [number, number] | null,
  width = 1,
) {
  return useQuery(pvQuery(path, hdu, pa, centre, width));
}

// The position-velocity diagrams of several cubes (as usePV: each its
// cube, of array 0, and its slit; none: none), in their order, with what
// failed (of: see useTogether)
export function usePVs(
  cuts: { path: string | undefined; pa: number; centre: [number, number] | null }[],
  of: string,
) {
  const results = useQueries({
    queries: keyed(cuts.map(({ path, pa, centre }) => pvQuery(path, 0, pa, centre, 1))),
  });
  return { diagrams: useTogether(results, of), error: errorOf(results) };
}

function pvQuery(
  path: string | undefined,
  hdu: number,
  pa: number,
  centre: [number, number] | null,
  width: number,
) {
  return {
    queryKey: keys.view('pv', path ?? '', hdu, pa, JSON.stringify(centre), width),
    enabled: path !== undefined,
    placeholderData: keepPreviousData,
    retry: triedAgain(0),
    queryFn: async ({ signal }: { signal: AbortSignal }): Promise<PVDiagram> => {
      const query = { hdu, pa, width, ...(centre ? { x: centre[0], y: centre[1] } : {}) };
      const frame = decodeFrame(
        await data(
          api.GET('/api/v1/views/pv/{path}', {
            signal,
            params: { path: { path: path ?? '' }, query },
            parseAs: 'arrayBuffer',
          }),
        ),
      );
      const header = frame.header as {
        positions: number[];
        spectral: number[];
        unit: string | null;
        step: number | null;
      };
      return {
        values: frame.arrays[0].values,
        positions: header.positions,
        spectral: header.spectral,
        unit: header.unit,
        step: header.step,
      };
    },
  };
}

// The cube of a galaxy rendered (see the server's /views/galaxy-cube): the
// path the views of cubes take it at, its shape (x, y, channels) and the
// unit of its channels; made again as the galaxy or its values change
export function useGalaxyCube(
  project: string,
  galaxy: Record<string, unknown> | undefined,
  properties: Record<string, unknown>,
  view: 'sky' | 'face-on' | 'edge-on',
  size = 160,
) {
  const label = useContext(RenderLabel);
  return useQuery({
    queryKey: keys.view(
      'galaxy-cube',
      project,
      JSON.stringify(galaxy ?? null),
      JSON.stringify(properties),
      view,
      size,
    ),
    enabled: galaxy !== undefined,
    placeholderData: keepPreviousData,
    retry: false,
    // (a cube is kept by the server for a while only)
    gcTime: 0,
    queryFn: ({ signal }) =>
      data(
        api.POST('/api/v1/views/galaxy-cube', {
          signal,
          body: { project, galaxy: galaxy ?? {}, properties, view, size, label },
        }),
      ),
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
      const frame = decodeFrame(
        await data(
          api.POST('/api/v1/views/galaxy', {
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
            parseAs: 'arrayBuffer',
          }),
        ),
      );
      const header = frame.header as {
        size: number;
        step: number;
        centre: [number, number];
        vsys: number | null;
        curves: GalaxyRender['curves'];
        problems: string[];
        extras: GalaxyExtraInfo[];
        masses: GalaxyRender['masses'];
      };
      const maps = Object.fromEntries(frame.arrays.map((a) => [String(a.info.name), a.values]));
      return {
        maps,
        size: header.size,
        step: header.step,
        centre: header.centre,
        vsys: header.vsys,
        curves: header.curves,
        problems: header.problems,
        extras: header.extras,
        masses: header.masses,
      };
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

// What changed in the recipe of a setup (its file as saved, with the
// pieces it names in place), or of a run (as it ran), since a run (its
// folder, or the id of its job while it waits; see the server's
// /setups/changes; null: either cannot be read); that of a setup
// asked again as the pieces of its project change (version: e.g. their
// times)
export function useRecipeChanges(path: string | null, since: string | null, version = '') {
  return useQuery(recipeChangesQuery(path, since, version));
}

// What changed in the recipe of a run since each of others, in their
// order (see useRecipeChanges; undefined until read, null if it cannot be)
export function useRecipeChangesSince(run: string | null, others: string[]) {
  return useQueries({
    queries: keyed(others.map((other) => recipeChangesQuery(run, other, ''))),
  }).map((query) => (query.isError ? null : query.data));
}

function recipeChangesQuery(path: string | null, since: string | null, version: string) {
  return {
    queryKey: keys.view('recipe-changes', path ?? '', since ?? '', version),
    enabled: path !== null && since !== null,
    retry: false,
    queryFn: ({ signal }: { signal: AbortSignal }) =>
      data(
        api.POST('/api/v1/setups/changes', {
          signal,
          body: { path: path ?? '', since: since ?? '' },
        }),
      ),
  };
}

// The progress of a fit, as its job reports it (see the library's
// FitProgress): how far the fitter is (done of total, in its unit, of a
// fitter of a fixed length; else null), what it is doing, the evaluations
// and the time so far
export interface FitReport {
  stage: string;
  nevals: number;
  elapsed: number;
  merit: string;
  best_chi2: number | null;
  final: boolean;
  done: number | null;
  total: number | null;
  unit: string | null;
  // (the models of each of its steps, if they are known; none of a run of
  // an older version)
  step_models?: number | null;
}

// A setup of a project of the given options (e.g. as it is edited), as
// the library describes it (see the server's /setups/describe): its
// parameters, each with the properties its layers give it and the file of
// the layer that does, and its problems; the last stays while the next
// comes
export function useSetupDescription(path: string, setup: Record<string, unknown> | undefined) {
  return useQuery(setupDescriptionQuery(path, setup));
}

// Setups described (as useSetupDescription), each of its file and its
// options, in their order (e.g. the best fits of runs)
export function useSetupDescriptions(
  setups: { path: string; setup: Record<string, unknown> | undefined }[],
) {
  return useQueries({
    queries: keyed(setups.map(({ path, setup }) => setupDescriptionQuery(path, setup))),
  }).map((result) => result.data);
}

// What the recipe of a setup is exported with (its file, as saved): its
// name, and the files that it names (see the server's /recipes); asked for
// anew each time
export function useRecipe(path: string) {
  return useQuery({
    queryKey: ['recipe', path],
    gcTime: 0,
    retry: false,
    queryFn: ({ signal }) =>
      data(api.GET('/api/v1/recipes/{path}', { signal, params: { path: { path } } })),
  });
}

function setupDescriptionQuery(path: string, setup: Record<string, unknown> | undefined) {
  return {
    queryKey: keys.view('setup', path, JSON.stringify(setup ?? null)),
    enabled: setup !== undefined,
    placeholderData: keepPreviousData,
    retry: false,
    queryFn: ({ signal }: { signal: AbortSignal }) =>
      data(api.POST('/api/v1/setups/describe', { signal, body: { path, setup: setup ?? {} } })),
  };
}

// A setup of a project of the given options (null: as its file has them,
// e.g. the best fit of a run, its fit/restart.yaml; none yet: nothing) at
// the starts of its parameters, as a fit evaluates it, through one of its
// observations (see the server's /views/setup-observed): as useObserved,
// with the residuals over the noise of the data, the merits of the setup
// there, and the index of the observation; or a part of its model alone,
// by its name (one of its parts), with that name
export function useSetupObserved(
  path: string,
  setup: Record<string, unknown> | null | undefined,
  observation: number,
  part: string | null = null,
) {
  return useQuery(setupObservedQuery(path, setup, observation, part));
}

// Setups observed (as useSetupObserved), each of its file, its options
// and its observation, in their order (e.g. the best fits of runs)
export function useSetupsObserved(
  setups: {
    path: string;
    setup: Record<string, unknown> | null | undefined;
    observation: number;
  }[],
) {
  return useQueries({
    queries: keyed(
      setups.map(({ path, setup, observation }) => setupObservedQuery(path, setup, observation)),
    ),
  });
}

function setupObservedQuery(
  path: string,
  setup: Record<string, unknown> | null | undefined,
  observation: number,
  part: string | null = null,
) {
  return {
    queryKey: keys.view(
      'setup-observed',
      path,
      JSON.stringify(setup ?? null),
      observation,
      part ?? '',
    ),
    enabled: setup !== undefined,
    placeholderData: keepPreviousData,
    retry: false,
    gcTime: 0,
    // (with the setup, the index of the observation and the part it is of:
    // e.g. the last kept while the next comes is of another)
    queryFn: async ({ signal }: { signal: AbortSignal }) => ({
      path,
      observation,
      part,
      ...(await data(
        api.POST('/api/v1/views/setup-observed', {
          signal,
          body: { path, setup: setup ?? null, observation, part },
        }),
      )),
    }),
  };
}

// The fluxes of the light of the model of a setup, as its file has it (e.g.
// the best fit of a run), through each of so many of its observations (see
// the server's /views/setup-fluxes; null of one without light in pixels),
// in their order; none until ready
export function useSetupFluxes(path: string, observations: number, ready: boolean) {
  return useQueries({
    queries: Array.from({ length: observations }, (_, observation) => ({
      queryKey: keys.view('setup-fluxes', path, observation),
      enabled: ready,
      retry: false,
      staleTime: Infinity,
      queryFn: ({ signal }: { signal: AbortSignal }) =>
        data(api.POST('/api/v1/views/setup-fluxes', { signal, body: { path, observation } })),
    })),
  });
}

// The fluxes that an observation sees (see useSetupFluxes)
export type SetupFluxes = NonNullable<ReturnType<typeof useSetupFluxes>[number]['data']>;

// A setup observed (see useSetupObserved)
export type SetupObserved = NonNullable<ReturnType<typeof useSetupObserved>['data']>;

// The χ² reduced of a setup of the given options at the starts of its
// parameters (of all its observations with data), as an observation of it
// already evaluated says it (see useSetupObserved: e.g. that of the board
// of the fit), without evaluating it again; null until one has
export function useSetupStartChi2(
  path: string,
  setup: Record<string, unknown> | null | undefined,
): number | null {
  const client = useQueryClient();
  const prefix = keys.view('setup-observed', path, JSON.stringify(setup ?? null));
  const read = () => {
    for (const [, observed] of client.getQueriesData<SetupObserved>({ queryKey: prefix })) {
      const chi2 = observed?.merits?.reduced_chi2;
      if (typeof chi2 === 'number') return chi2;
    }
    return null;
  };
  return useSyncExternalStore((changed) => client.getQueryCache().subscribe(changed), read, read);
}

// The global profiles of the data of an observation and of each of several
// models of it, in their order, and the error of that of the data, if given
// (cubes of one shape, at their paths; e.g. of useSetupObserved): their sums
// in each channel over the pixels where the data have signal above a
// signal-to-noise ratio (see the server's /views/profiles)
export function useProfilesOf(
  data: string | undefined,
  models: (string | undefined)[],
  error: string | undefined,
  snr: number,
  of: string,
) {
  const results = useQueries({
    queries: keyed(models.map((model) => profilesQuery(data, model, error, snr))),
  });
  return { profiles: useTogether(results, of), error: errorOf(results) };
}

function profilesQuery(
  data: string | undefined,
  model: string | undefined,
  error: string | undefined,
  snr: number,
) {
  return {
    queryKey: keys.view('profiles', data ?? '', model ?? '', error ?? '', snr),
    enabled: data !== undefined && model !== undefined,
    placeholderData: keepPreviousData,
    retry: triedAgain(0),
    queryFn: ({ signal }: { signal: AbortSignal }) =>
      readProfiles(signal, data ?? '', model ?? '', error, snr),
  };
}

// Read the model of an observation, at the path of its cube, as FITS
export function useReadModel() {
  const client = useQueryClient();
  return (path: string) =>
    client.fetchQuery({
      queryKey: keys.view('fits', path),
      gcTime: 0,
      retry: false,
      queryFn: async () =>
        (await data(
          api.GET('/api/v1/views/fits/{path}', {
            params: { path: { path }, query: { kind: 'model' } },
            parseAs: 'blob',
          }),
        )) as Blob,
    });
}

function readProfiles(
  signal: AbortSignal,
  cube: string,
  model: string,
  error: string | undefined,
  snr: number,
) {
  return data(
    api.GET('/api/v1/views/profiles', {
      signal,
      params: { query: { data: cube, model, snr, ...(error ? { error } : {}) } },
    }),
  );
}

// A galaxy as an observation of its project sees it (see the server's
// /views/observed): the observation by name, or its options (e.g. as it
// is edited), paired with a dataset of the project if given (the data
// win: their grid is that of the model): its model of each item (and the
// data, if any), each kept by the server for the views of cubes; the type
// of the observation; what the library noted; and where the galaxy is for
// it. Asked again as the galaxy, its values, the observation or the
// dataset change.
export function useObserved(
  project: string,
  galaxy: Record<string, unknown> | undefined,
  properties: Record<string, unknown>,
  observation: string | Record<string, unknown> | null,
  // (the options of the observation, and of the dataset, so that it is
  // asked again as they change)
  seen: unknown,
  // (what it is of, for the Activity drawer: else as the screen says)
  of?: string,
  // (the dataset of the project it is paired with, by name; none: none)
  dataset: string | null = null,
  // (the galaxy moved on the sky, x and y, arcsec: e.g. as it is dragged
  // in a picture; none: none)
  shift: [number, number] | null = null,
  // (whether its model comes with the noise of the observation too)
  noise = false,
) {
  const screen = useContext(RenderLabel);
  const label = of ?? screen;
  return useQuery({
    queryKey: keys.view(
      'observed',
      project,
      JSON.stringify(galaxy ?? null),
      JSON.stringify(properties),
      JSON.stringify(observation),
      dataset ?? '',
      JSON.stringify(seen ?? null),
      JSON.stringify(shift),
      String(noise),
    ),
    enabled: galaxy !== undefined && observation !== null,
    placeholderData: keepPreviousData,
    retry: false,
    // (its arrays are kept by the server for a while only)
    gcTime: 0,
    queryFn: ({ signal }) =>
      data(
        api.POST('/api/v1/views/observed', {
          signal,
          body: {
            project,
            galaxy: galaxy ?? {},
            properties,
            observation: observation ?? '',
            dataset,
            shift,
            noise,
            label,
          },
        }),
      ),
  });
}

// A galaxy as an observation sees it (see useObserved)
export type Observed = NonNullable<ReturnType<typeof useObserved>['data']>;

// The field of a render of a galaxy: its width and its centre (x, y;
// arcsec, as the model measures positions)
type GalaxyField = { width: number; centre: [number, number] };

// The sampling of an observation of options of a piece of a project alone
// (see the server's /observations/sampling): its field on the sky and its
// channels, as far as the library can make it; the last stays while the
// next comes
export function useObservationSampling(
  project: string,
  observation: Record<string, unknown> | undefined,
  depends: unknown = null,
) {
  return useQuery({
    queryKey: keys.view(
      'observation-sampling',
      project,
      JSON.stringify(observation ?? null),
      JSON.stringify(depends),
    ),
    enabled: observation !== undefined,
    placeholderData: keepPreviousData,
    retry: false,
    queryFn: ({ signal }) =>
      data(
        api.POST('/api/v1/observations/sampling', {
          signal,
          body: { project, observation: observation ?? {} },
        }),
      ),
  });
}

// The sampling of an observation (see useObservationSampling)
export type ObservationSampling = NonNullable<ReturnType<typeof useObservationSampling>['data']>;

// The runs of the fits of a project, newest first, each with the datasets
// that it fitted (see the server's /fitted): what a comparison can compare
export function useFittedRuns(project: string) {
  return useQuery({
    queryKey: ['fitted', project],
    queryFn: ({ signal }) =>
      data(api.GET('/api/v1/fitted/{project}', { signal, params: { path: { project } } })),
  });
}

// A dataset of a project drawn small (see the server's /datasets/picture):
// of a cube, its light summed over its channels; of maps, its velocities
// (centred on their median), if it has them, else its first map; at most
// size pixels across (none: nothing); a dataset by name, drawn anew as
// it is saved (by its time, as its project gives it)
export function useDatasetPicture(
  project: string,
  dataset: string | Record<string, unknown> | null,
  size = 48,
) {
  const saved =
    useProject(project).data?.modified.datasets?.[typeof dataset === 'string' ? dataset : ''] ?? '';
  return useQuery({
    queryKey: keys.view('dataset-picture', project, JSON.stringify(dataset), size, saved),
    enabled: dataset !== null,
    retry: false,
    staleTime: Infinity,
    queryFn: async ({ signal }) => {
      const picture = await data(
        api.POST('/api/v1/datasets/picture', {
          signal,
          body: { project, dataset: dataset ?? '', size },
        }),
      );
      return {
        ...picture,
        values: Float32Array.from(picture.values, (v) => (v === null ? NaN : v)),
      };
    },
  });
}

// What a dataset of a project gives an observation of a type (none: of
// that of such data), to copy into it (see the server's
// /observations/of-dataset): that type, the options of its sampling, and
// the Gaussian of its beam, if it has one
interface DatasetGivesAsked {
  project: string;
  dataset: string;
  type?: string;
}

export function useDatasetGives() {
  return useMutation({
    mutationFn: ({ project, dataset, type }: DatasetGivesAsked) =>
      data(api.POST('/api/v1/observations/of-dataset', { body: { project, dataset, type } })),
  });
}

// The same, as a dataset is (read anew as it is saved, by its time, as its
// project gives it; none: nothing)
export function useGivenByDataset(project: string, dataset: string | null, type: string) {
  const saved = useProject(project).data?.modified.datasets?.[dataset ?? ''] ?? '';
  return useQuery({
    queryKey: keys.view('dataset-gives', project, dataset ?? '', type, saved),
    enabled: dataset !== null,
    retry: false,
    staleTime: Infinity,
    queryFn: ({ signal }) =>
      data(
        api.POST('/api/v1/observations/of-dataset', {
          signal,
          body: { project, dataset: dataset ?? '', type },
        }),
      ),
  });
}
