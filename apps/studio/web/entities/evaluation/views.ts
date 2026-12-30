// The views of cubes in the form that the pictures use. A view has the answer of the server and the
// arrays that belong to it, by the kind of array, e.g. data or model (see the server's
// views/cut.py).
import type {
  ArrayKind,
  MomentName,
  Plane,
  Spectrum,
  Views,
  ViewsRequest,
} from '@/shared/api/contract';
import { unitText } from '@/shared/lib/units';

export type ViewRequest = ViewsRequest['views'][number];
export type ViewAnswer = Views['views'][number];
export type ViewName = ViewRequest['view'];
export type RequestOf<Name extends ViewName> = Extract<ViewRequest, { view: Name }>;

// A position-velocity diagram. `values` has a row of positions for each channel. `positions` are
// the offsets along the slit from its middle, in steps, positive towards its position angle. `step`
// is the size of a step (arcsec), null if it is not known. `spectral` are the coordinates of the
// channels, and `unit` is their unit, null if they are just the numbers of the channels.
export interface PVDiagram {
  values: Float32Array;
  positions: number[];
  step: number | null;
  spectral: number[];
  unit: string | null;
}

// What each kind of view gives for one array
export interface Seen {
  planes: Plane & { values: Float32Array };
  spectra: Spectrum;
  profiles: Spectrum;
  moments: ReadonlyMap<MomentName, Float32Array>;
  pv: PVDiagram;
}

export interface ViewData<Name extends ViewName> {
  answer: Extract<ViewAnswer, { view: Name }>;
  // The arrays that were asked for and exist, by their kind
  of: Partial<Record<ArrayKind, Seen[Name]>>;
}

type Arrays = ReadonlyMap<string, Float32Array>;

const READ: {
  [Name in ViewName]: (answer: ViewData<Name>['answer'], arrays: Arrays) => ViewData<Name>['of'];
} = {
  planes: ({ planes }, arrays) =>
    byKind(planes, (plane) => ({ ...plane, values: arrays.get(plane.array)! })),
  spectra: ({ spectra }) => byKind(spectra, (spectrum) => spectrum),
  profiles: ({ spectra }) => byKind(spectra, (spectrum) => spectrum),
  moments: ({ maps }, arrays) =>
    byKind(maps, ({ kind }) => {
      const own = maps.filter((map) => map.kind === kind);
      return new Map(own.map(({ name, array }) => [name, arrays.get(array)!]));
    }),
  pv: ({ diagrams, positions, pixel_scale: step, spectral_axis: axis }, arrays) =>
    byKind(diagrams, ({ array }) => {
      const values = arrays.get(array)!;
      const numbers = Array.from({ length: values.length / positions.length }, (_, c) => c);
      return {
        values,
        positions,
        step,
        spectral: axis?.values ?? numbers,
        unit: axis && unitText(axis.unit),
      };
    }),
};

function byKind<T extends { kind: ArrayKind }, U>(
  all: readonly T[],
  into: (one: T) => U,
): Partial<Record<ArrayKind, U>> {
  return Object.fromEntries(all.map((one) => [one.kind, into(one)]));
}

/**
 * The view from an answer of the server and its arrays. Throws an error if the server has refused
 * the view.
 */
export function viewOf<Name extends ViewName>(
  name: Name,
  answer: ViewAnswer | undefined,
  arrays: Arrays,
): ViewData<Name> {
  if (answer?.view === 'refused') throw new Error(answer.problem);
  const own = answer as ViewData<Name>['answer'];
  return { answer: own, of: READ[name](own, arrays) };
}
