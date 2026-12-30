// The views of cubes as the pictures take them: what the server answers of
// each, and its arrays, by the kind of array that they are of (see the
// server's views/cut.py).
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

// A position-velocity diagram: its values (channels, positions), its positions
// along the slit, in steps from its middle, positive towards its position
// angle, and the size of a step (arcsec; null: not known); the coordinates of
// its channels, and their unit (null: they are numbers of channels)
export interface PVDiagram {
  values: Float32Array;
  positions: number[];
  step: number | null;
  spectral: number[];
  unit: string | null;
}

// What a view shows of an array of a kind
export interface Seen {
  planes: Plane & { values: Float32Array };
  spectra: Spectrum;
  profiles: Spectrum;
  moments: ReadonlyMap<MomentName, Float32Array>;
  pv: PVDiagram;
}

export interface ViewData<Name extends ViewName> {
  answer: Extract<ViewAnswer, { view: Name }>;
  // Those of the kinds asked for that are there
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

/** A view, of an answer and the arrays that came with it; throws why there is none. */
export function viewOf<Name extends ViewName>(
  name: Name,
  answer: ViewAnswer | undefined,
  arrays: Arrays,
): ViewData<Name> {
  if (answer?.view === 'refused') throw new Error(answer.problem);
  const own = answer as ViewData<Name>['answer'];
  return { answer: own, of: READ[name](own, arrays) };
}
