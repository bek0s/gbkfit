// The problems of the draft of a dataset, each with the path of the field that fixes it:
// - a problem of an item starts with the key of the item, e.g. [key, 'data'], [key, 'error_kind']
// or, from the library, [key, 'spectral', 'unit']
// - ['footprint'] is for the footprint and ['prepare'] for the edits
// - ['files'] is used if no map has data
//
// The library checks whether the files fit together, and the caller checks the name of the dataset.
import type { DataArray } from '@/shared/api/contract';
import type { Problem } from '@/shared/lib/problems';
import { imagesOf, kept } from './arrays';
import { isEmpty, type DatasetItem, type Role } from './item';
import { KINDS, type DatasetKind, type ItemSlot } from './kinds';
import { errorsMadeFrom } from './preparation';
import { hasEdits, typedRangeOf, typedIn } from './prepEdits';
import {
  arrayToChoose,
  errorKindOf,
  isReading,
  NO_ARRAYS,
  planeToChoose,
  type Arrays,
  type DraftArrays,
} from './resolved';
import { typedNumber } from './typed';

// The problems of a draft. Something that the user still has to give is an error. A problem from
// the library keeps its severity.
export function draftProblems(resolved: DraftArrays): Problem[] {
  const ofHeaders = Object.entries(headerProblems(resolved)).flatMap(([key, problems]) =>
    problems.map(({ severity, path, message }): Problem => ({
      severity,
      path: [key, ...path],
      message,
    })),
  );
  return [
    ...itemsProblems(resolved),
    ...footprintProblems(resolved),
    ...ofHeaders,
    ...editProblems(resolved),
  ];
}

// Whether a draft is complete enough for the library to check it: all files are described, and each
// item has data
export function isWhole(resolved: DraftArrays): boolean {
  const { slots, draft, arrays } = resolved;
  const hasData = ({ key }: ItemSlot) => {
    const { data } = draft.items[key].files;
    return data !== undefined && !planeToChoose(data, arrays[key]?.found.data);
  };
  return !isReading(resolved) && slots.every(hasData);
}

// The problems that the library finds in the dataset of a draft, with their paths on the page. A
// warning about missing errors is left out if the preparation makes them.
export function libraryProblems(draft: DraftArrays, found: readonly Problem[]): Problem[] {
  const areErrorsMade = errorsMadeFrom(draft) !== null;
  return found
    .filter(
      ({ severity, path }) =>
        !(areErrorsMade && severity === 'warning' && path.join('.') === 'error'),
    )
    .map(({ severity, path, message }) => ({
      severity,
      path: pagePath(draft.kind, path),
      message,
    }));
}

// The path on the page for an option of a dataset. An option of a cube or a flux map belongs to its
// only item, except for the footprint.
function pagePath(kind: DatasetKind, path: Problem['path']): Problem['path'] {
  return kind === 'moments' || path.length === 0 || path[0] === 'footprint'
    ? path
    : [KINDS[kind].first[0], ...path];
}

const error = (path: Problem['path'], message: string): Problem => ({
  severity: 'error',
  path,
  message,
});

const fileName = (path: string | undefined) => path?.split('/').pop();

// The inputs that are missing or wrong in the files of the items
function itemsProblems({ kind, slots, draft, arrays }: DraftArrays): Problem[] {
  if (kind === 'moments' && slots.every(({ key }) => isEmpty(draft.items[key])))
    return [error(['files'], 'no map has data')];
  return slots.flatMap(({ key }) =>
    itemProblems(draft.items[key], arrays[key] ?? NO_ARRAYS).map(({ path, message }): Problem =>
      error([key, ...path], message),
    ),
  );
}

function itemProblems(item: DatasetItem, arrays: Arrays): Pick<Problem, 'path' | 'message'>[] {
  const { data } = item.files;
  if (data === undefined) return [{ path: ['data'], message: 'missing' }];
  if (arrays.errors.data) {
    const message = `'${fileName(data.file)}' unreadable · ${arrays.errors.data}`;
    return [{ path: ['data'], message }];
  }
  // The errors and the mask are only checked when the array of the data is known
  if (arrays.found.data === undefined) return [];
  const images = imagesOf(arrays.found.data).length;
  const { errorValue } = item;
  return [
    planeToChoose(data, arrays.found.data) && {
      path: ['data', 'plane'],
      message: `plane not chosen · one of ${images}`,
    },
    companionProblem(item, arrays, 'error', 'errors'),
    companionProblem(item, arrays, 'mask', 'mask'),
    errorValue?.trim() === '' && { path: ['error'], message: 'value missing' },
    errorValue !== null &&
      errorValue.trim() !== '' &&
      !(Number(errorValue) > 0) && { path: ['error'], message: `error '${errorValue}' not > 0` },
  ].filter((problem) => problem !== false && problem !== null);
}

// The problem of the file of errors or of the mask of an item; null if there is none
function companionProblem(
  item: DatasetItem,
  arrays: Arrays,
  role: Exclude<Role, 'data'>,
  name: string,
) {
  const file = item.files[role];
  const found = arrays.found[role];
  if (arrays.errors[role])
    return { path: [role], message: `${name} unreadable · ${arrays.errors[role]}` };
  if (arrayToChoose(file, arrays.inFile[role]))
    return { path: [role], message: `${name} array not chosen` };
  if (planeToChoose(file, found))
    return { path: [role, 'plane'], message: `${name} plane not chosen` };
  const isKindMissing =
    role === 'error' && found && item.errorValue === null && errorKindOf(item, arrays) === null;
  return isKindMissing
    ? { path: ['error_kind'], message: 'error kind missing · σ, σ² or 1/σ²' }
    : null;
}

function footprintProblems({ draft, footprint }: DraftArrays): Problem[] {
  if (draft.footprint === undefined) return [];
  if (footprint.error)
    return [error(['footprint'], `'${fileName(draft.footprint.file)}' unreadable`)];
  if (arrayToChoose(draft.footprint, footprint.inFile))
    return [error(['footprint'], 'footprint array not chosen')];
  return planeToChoose(draft.footprint, footprint.found)
    ? [error(['footprint', 'plane'], 'footprint plane not chosen')]
    : [];
}

// The problems that the library finds in the headers of the data, by the key of the item. There are
// none while a file is read again, because the old problems concern the old options.
export function headerProblems({ slots, arrays }: DraftArrays): Record<string, Problem[]> {
  if (slots.some(({ key }) => !(arrays[key] ?? NO_ARRAYS).current)) return {};
  return Object.fromEntries(slots.map(({ key }) => [key, arrays[key]?.found.data?.problems ?? []]));
}

// The first problem of the edits. They are only checked if there are data.
function editProblems(resolved: DraftArrays): Problem[] {
  const { kind, slots, draft } = resolved;
  const { edits } = draft;
  const data = firstData(resolved);
  if (!data) return [];
  const keys = slots.map(({ key }) => key);
  const wrong = typedIn(edits, keys).find((text) => Number.isNaN(typedNumber(text)));
  if (wrong !== undefined) return [error(['prepare'], `'${wrong}' not a number`)];
  const [nx, ny, nchannels] = kept(data);
  const axes = [
    { name: 'x', typed: edits.x, size: nx },
    { name: 'y', typed: edits.y, size: ny },
    ...(kind === 'cube' ? [{ name: 'channels', typed: edits.channels, size: nchannels }] : []),
  ];
  for (const { name, typed, size } of axes) {
    const [first, last] = typedRangeOf(typed, size) ?? [0, size - 1];
    if (!(0 <= first && first <= last && last < size))
      return [error(['prepare'], `${name} ${first}–${last} outside 0–${size - 1}`)];
  }
  if (kind === 'moments' && hasEdits(edits, keys) && errorKindsOf(resolved).size > 1)
    return [error(['prepare'], 'error kinds differ · prep needs one')];
  // Sigma clipping also removes the line emission of a cube
  const areClipped = keys.some((key) => (edits.values[key]?.sigma ?? '').trim() !== '');
  if (kind === 'cube' && areClipped) {
    const message = 'outliers σ on a cube · removes line emission';
    return [{ severity: 'warning', path: ['prepare'], message }];
  }
  return [];
}

// The first data with the right number of axes for the kind
function firstData({ kind, slots, arrays }: DraftArrays): DataArray | undefined {
  return slots
    .map(({ key }) => arrays[key]?.found.data)
    .find((data) => data !== undefined && kept(data).length === KINDS[kind].ndim);
}

// The kinds of errors in the files of the items, as far as they are known
function errorKindsOf({ slots, draft, arrays }: DraftArrays) {
  const items = slots
    .map(({ key }) => ({ item: draft.items[key], arrays: arrays[key] ?? NO_ARRAYS }))
    .filter(({ item }) => item.files.error !== undefined && item.errorValue === null);
  return new Set(
    items.map(({ item, arrays }) => errorKindOf(item, arrays)).filter((kind) => kind !== null),
  );
}
