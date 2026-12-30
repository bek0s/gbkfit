// Which folders of a project the server reads for an answer. Most questions of the page contain the
// edited options of a piece, so the server only reads the other pieces that these options name, and
// the data files.
import { evaluatedBy, type Subject } from '@/entities/evaluation/queries';
import type { PieceFolder } from '@/shared/api/contract';
import { isOfDraft, type DraftPath } from '@/shared/api/drafts';

/** Stands for the data files, which any options can name. */
export const DATA = 'data';

type Folders = readonly PieceFolder[];

const NONE: Folders = [];
const OF_SETUP: Folders = [
  'galaxies',
  'lenses',
  'observations',
  'psfs',
  'lsfs',
  'noise',
  'datasets',
  'fitters',
  'params',
];
// The observation itself is read if it is given by its name
const OF_OBSERVATION: Folders = ['observations', 'psfs', 'lsfs', 'noise', 'datasets'];
// The setups can declare lines
const OF_GALAXY: Folders = ['setups'];

const BY_DRAFT: Record<DraftPath, Folders> = {
  '/descriptions/data-file': NONE,
  '/descriptions/dataset': NONE,
  '/descriptions/dataset-values': NONE,
  '/descriptions/dataset-sampling': ['datasets'],
  '/descriptions/fitter': NONE,
  '/descriptions/galaxy': OF_GALAXY,
  '/descriptions/galaxy-values': OF_GALAXY,
  '/descriptions/lens': NONE,
  '/descriptions/lsf': NONE,
  '/descriptions/noise': NONE,
  '/descriptions/observation': [...OF_OBSERVATION, 'setups'],
  '/descriptions/psf': NONE,
  '/descriptions/setup': OF_SETUP,
  '/renders/dataset-thumbnail': ['datasets'],
  '/renders/galaxy-curves': NONE,
  '/renders/galaxy-extra': NONE,
  '/renders/galaxy-light': NONE,
  '/renders/galaxy-maps': NONE,
  '/renders/galaxy-slices': NONE,
  '/renders/galaxy-volume': NONE,
  '/renders/lens': NONE,
  '/renders/lsf': NONE,
  '/renders/psf': NONE,
  '/renders/regions': [...OF_OBSERVATION, 'setups'],
  '/renders/setup-curves': OF_SETUP,
};

// A run has copies of all its pieces
const BY_MODEL: Record<Exclude<Subject['kind'], 'run'>, Folders> = {
  setup: OF_SETUP,
  galaxy: NONE,
  'galaxy-through': OF_OBSERVATION,
};

/**
 * Whether an answer in the cache depends on one of the changed folders of a project, or on its data
 * files (DATA).
 */
export function isMadeOf(
  queryKey: readonly unknown[],
  project: string,
  changed: ReadonlySet<PieceFolder | typeof DATA>,
): boolean {
  const reads = readsOf(queryKey, project);
  return reads !== null && (changed.has(DATA) || reads.some((folder) => changed.has(folder)));
}

// The folders that an answer depends on; null if it does not depend on the project
function readsOf(queryKey: readonly unknown[], project: string): Folders | null {
  if (isOfDraft(queryKey)) {
    const [, path, body] = queryKey;
    return body?.project === project ? BY_DRAFT[path] : null;
  }
  const model = evaluatedBy(queryKey);
  return model === null || model.kind === 'run' || model.project !== project
    ? null
    : BY_MODEL[model.kind];
}
